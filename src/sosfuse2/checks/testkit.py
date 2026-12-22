"""Test-only helpers for optional research data.

The package tests run on their own. A test that reads a research record asks for it through sky_sos():
with SOSFUSE2_SKY_SOS_ROOT unset the test is skipped, with the
variable set but the record missing the test FAILS (a wrong root or a moved record must not look like a pass).
Both unittest and pytest honour unittest.SkipTest, so the same helper serves the dual-mode harnesses.
"""

import contextlib
import importlib
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

from ..foundation import paths

ENV = 'SOSFUSE2_SKY_SOS_ROOT'
KNOWN_FAILURES_DOC = 'docs/KNOWN_FAILURES.md'


@contextlib.contextmanager
def legacy_module_aliases(*names):
    """Temporarily expose moved modules while a research record is loaded."""
    targets = {
        'reference': 'sosfuse2.backends.numpy_reference',
        'arithmetic': 'sosfuse2.backends.arithmetic',
        'timers': 'sosfuse2.foundation.timers',
        'host_cache': 'sosfuse2.precompute.host_cache',
        'fused': 'sosfuse2.solve.source_solver',
        'run_gpu_state_v3': 'sosfuse2.jobs.run_state',
        'geometry': 'sosfuse2.solve.ray_geometry',
        'spectral': 'sosfuse2.atmosphere.spectral',
        'density': 'sosfuse2.atmosphere.density',
        'air_wavelength': 'sosfuse2.atmosphere.air_wavelength',
    }
    package = importlib.import_module('sosfuse2')
    modules = {name: importlib.import_module(targets[name]) for name in names}
    missing = object()
    saved = {
        name: (sys.modules.get('sosfuse2.' + name, missing), getattr(package, name, missing))
        for name in modules
    }
    try:
        for name, module in modules.items():
            sys.modules['sosfuse2.' + name] = module
            setattr(package, name, module)
        yield
    finally:
        for name, (old_module, old_attr) in saved.items():
            key = 'sosfuse2.' + name
            if old_module is missing:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = old_module
            if old_attr is missing:
                package.__dict__.pop(name, None)
            else:
                setattr(package, name, old_attr)


def write_kernel(folder):
    """Materialize the translation unit for host compilers and test includes."""
    path = Path(folder).resolve() / 'kernel.cu'
    path.write_bytes(paths.kernel_bytes())
    return path


def require_tool(name):
    """Skip the calling test when an external executable (clang++, clang) is not on PATH (docs/CHECKS.md tier 1).

    Both unittest and pytest honour unittest.SkipTest. Inside a CLI harness (`python -m sosfuse2.tests.test_strato_order --out …`)
    the exception propagates: a research run without the compiler stops with a readable reason instead of FileNotFoundError.
    """
    path = shutil.which(name)
    if path is None:
        raise unittest.SkipTest(f'E_TOOL_MISSING: {name!r} not on PATH')
    return path


def numpy_dispatch():
    """NumPy's runtime SIMD dispatch targets enabled on this CPU (the 'found' list of `numpy.show_runtime()`), e.g.
    ('X86_V3', 'X86_V4'). NPY_DISABLE_CPU_FEATURES is honoured. Empty when NumPy does not expose the tables."""
    try:
        from numpy._core._multiarray_umath import __cpu_dispatch__, __cpu_features__
    except ImportError:
        return ()
    return tuple(f for f in __cpu_dispatch__ if __cpu_features__.get(f))


def numpy_avx512():
    """True when NumPy dispatches AVX-512 kernels here (X86_V4 or an AVX512_* target)."""
    return any(f == 'X86_V4' or f.startswith('AVX512') for f in numpy_dispatch())


def known_failure(ident, reason, when=None):
    """Decorator for a case in the known failure set (entries in docs/KNOWN_FAILURES.md).

    Without `when` it is `xfail(strict=True)`: the case still runs, a failure is the expected outcome, and a pass turns the
    run red so the entry gets retired instead of lingering. With `when` (a bool) the entry is platform-dependent: where
    `when` is true the case is `xfail(strict=False)` (a pass is reported as XPASS, not an error, because the outcome there
    depends on the CPU), and elsewhere it runs as a normal test that must pass. Under the research CLI harnesses
    (`unittest.main()`, no pytest import) the decorator is a no-op and the case fails as before.
    """
    try:
        import pytest
    except ImportError:  # unittest.main() research harness without the test extra
        return lambda f: f
    text = f'{ident}: {reason} (see {KNOWN_FAILURES_DOC})'
    if when is None:
        return pytest.mark.xfail(strict=True, reason=text)
    return pytest.mark.xfail(bool(when), strict=False, reason=text)


def sky_sos_root():
    """The research data root or None (unset). An env value that is not a directory is an error (paths.sky_sos_root
    raises E_SKY_SOS_ROOT), never a silent skip."""
    return paths.sky_sos_root()


def research_inputs(section):
    """Read a section of the research checkout's optional test input configuration."""
    root = sky_sos_root()
    if root is None:
        raise unittest.SkipTest(f'needs research test inputs (set {ENV})')
    manifest = root / '.sosfuse2-test-inputs.json'
    try:
        values = json.loads(manifest.read_text())[section]
        if not isinstance(values, dict):
            raise ValueError('expected an object')
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise AssertionError(f'E_SKY_SOS_RECORD: cannot read research input section {section!r} from {manifest.name}') from exc
    return values


def sky_sos(*relative):
    """Path of a research record: SkipTest when the root is unset, AssertionError when the record is missing."""
    root = sky_sos_root()
    rel = '/'.join(relative)
    if root is None:
        raise unittest.SkipTest(f'needs upstream input {rel} (set {ENV})')
    p = root.joinpath(*relative)
    if not p.exists():
        raise AssertionError(f'E_SKY_SOS_RECORD: {ENV} is set but {p} is missing')
    return p


def test_input_file(variable):
    """Return the configured file, or skip the case that needs it."""
    value = os.environ.get(variable, '').strip()
    if not value:
        raise unittest.SkipTest(f'set {variable} to run this case')
    path = Path(value).expanduser()
    if not path.is_file():
        raise unittest.SkipTest(f'{variable} does not name an available file')
    return path


def sky_sos_optional(*relative):
    """Path of a local research record, or None when the root or the file is absent (the caller skips)."""
    root = sky_sos_root()
    if root is None:
        return None
    p = root.joinpath(*relative)
    return p if p.exists() else None


def scratch(prefix):
    """Fresh output folder for a harness run, under $TMPDIR and outside the package."""
    return Path(tempfile.mkdtemp(prefix=prefix + '-', dir=scratch_parent()))


@contextlib.contextmanager
def socket_root(prefix, name='socket'):
    """Temporary folder that can hold the Unix socket `name`; unittest.SkipTest when $TMPDIR is too long for one.

    The persistent queue listens on `<root>/socket`, and sockaddr_un.sun_path holds 104 bytes on macOS and 108 on Linux
    (terminator included). A longer path fails in bind() with `AF_UNIX path too long`; docs/CHECKS.md says to keep TMPDIR short.
    Skipping with the measured length says so up front and keeps the failure out of the result of a host that cannot run it.
    """
    limit = 104 if sys.platform == 'darwin' else 108
    with tempfile.TemporaryDirectory(prefix=prefix) as directory:
        need = len(os.fsencode(str(Path(directory) / name))) + 1
        if need > limit:
            raise unittest.SkipTest(
                f'E_SOCKET_PATH_TOO_LONG: {need} bytes needed, {limit} allowed; shorten TMPDIR (docs/CHECKS.md)'
            )
        yield directory


def scratch_parent():
    p = Path(
        os.environ.get('SOSFUSE2_TEST_SCRATCH', '').strip()
        or Path(tempfile.gettempdir()) / f'sosfuse2-tests-{os.getuid()}'
    )
    p.mkdir(parents=True, exist_ok=True)
    return p


def outside_package(path):
    """Harness --out folders must not land inside the installed package."""
    p = Path(path).resolve()
    try:
        p.relative_to(paths.PKG)
    except ValueError:
        return p
    raise ValueError(f'E_TEST_OUTPUT: {p} is inside the sosfuse2 package; use a folder under {scratch_parent()}')


def synthetic_o4(root):
    """Test-only, visibly synthetic positive spectrum; no HITRAN source or data."""
    import json
    import numpy as np
    from ..atmosphere.minor_absorbers import CIA_SHA, O4_NAME, UNITS, asset_fields, fine_grid

    fine, grid = fine_grid()
    values = np.where(grid <= 653.842, 1e-56 * (1 + np.exp(-(((grid - 577) / 12) ** 2))), 0.0)
    doc = dict(
        format='o4-fine-v1',
        **asset_fields(fine, paths.PKG / 'asset_tools' / 'generate_minor_absorbers.py'),
        o4=values.tolist(),
        units=dict(wavelength_nm='nm (air)', o4=UNITS['o4']),
        source=dict(sha256=CIA_SHA, note='SYNTHETIC TEST FIXTURE; not HITRAN measurements'),
    )
    path = Path(root) / 'assets' / O4_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1, allow_nan=False) + '\n')
    return path


def sun_scope(height=1.2):
    """Module callables bound only to the selected aerosol profile."""
    from functools import partial
    from types import SimpleNamespace

    from sosfuse2.rays import shell_segments as columns
    from sosfuse2.solve.engine import SunGeometryBinder
    from sosfuse2.atmosphere.column_settings import ColumnSettings
    from sosfuse2.atmosphere.tropo_profile import ExponentialProfile

    aerosol = ExponentialProfile(height, clamp=True)
    return SimpleNamespace(
        columns=ColumnSettings(), table_cache=None,
        R=columns.R,
        Z=columns.Z,
        probe=SimpleNamespace(gl=columns.gl, frame=columns.frame, boundaries=columns.boundaries),
        profiles=partial(columns.profiles, aerosol),
        geometry_segments=partial(columns.geometry_segments, aerosol),
        total_columns=partial(columns.total_columns, aerosol),
        SunGeometry=SunGeometryBinder(aerosol, height, aerosol.descriptor()),
        AER_HEIGHT=height,
        AER_PROFILE=aerosol,
        aerosol_descriptor=aerosol.descriptor(),
    )
