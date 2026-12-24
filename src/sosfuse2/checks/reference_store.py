"""Fixed reference data of the numerical checks: fixtures, baselines, anchors and the records written beside them."""

import copy, datetime as dt, hashlib, io, json, os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
import numpy as np
from ..foundation import paths, run_file

REFERENCE_DATA = paths.REFERENCE_DATA  # fixtures.json, anchors.json, baselines/{manifest.json,numpy/,<toolkey>/}
STAGE1 = ('FMAD', 'FASTMATH')
CONTROLS = ('kernel_flags', 'block_size', 'fmad', 'fastmath')  # execution values every fixture fixes


class CheckError(Exception):
    """Configuration / environment failure: exit 2 with a stable code."""

    def __init__(self, code, detail=''):
        super().__init__(f'{code}: {detail}')
        self.code = code


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def jdump(path, data):
    path = Path(path)
    payload = json.dumps(data, indent=1, default=str, allow_nan=False) + '\n'
    with NamedTemporaryFile(dir=path.parent, mode='w', delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(payload)
            stream.close()
            tmp.chmod(path.stat().st_mode & 0o777 if path.exists() else 0o644)
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def report_json(report):
    nonfinite = {}

    def clean(value, path):
        if isinstance(value, dict):
            return {key: clean(v, f'{path}.{key}') for key, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [clean(v, f'{path}[{i}]') for i, v in enumerate(value)]
        if isinstance(value, (float, np.floating)) and not np.isfinite(value):
            nonfinite[path] = 'nan' if np.isnan(value) else '+inf' if value > 0 else '-inf'
            return None
        return value

    result = clean(report, '$')
    if nonfinite:
        result['nonfinite'] = nonfinite
    return result


def file_sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha(a):
    """Integrity fingerprint of an array: dtype, shape and raw bytes (+0/-0 and NaN payloads differ)."""
    a = np.ascontiguousarray(a)
    return hashlib.sha256(f'{a.dtype.str}{a.shape}'.encode() + a.tobytes()).hexdigest()


def load_fixtures():
    return json.loads((REFERENCE_DATA / 'fixtures.json').read_text())


def config(name):
    return json.loads((paths.CONFIGS / f'{name}.json').read_text())


def state_id(fx):
    return 'CHECK_' + fx.replace('-', '_')


def fixture_state(F, fx, solve=False):
    """② uses the product state; ① (reduced solve) the same state with F['solve_parameters'] (the product AOD .4 does not
    converge on the reduced grid: 8/15 after 64 evaluations). A fixture's 'parameters' override the product
    values (FX-A: albedo 0.3, so the boundary term that alone consumes main-ray endpoint columns is not zero)."""
    s = copy.deepcopy(F['state'])
    s['id'] = state_id(fx)
    s['runnable'] = True
    if not F['fixtures'][fx]['stratosphere']:
        s['stratosphere']['status'] = 'disabled'
    for key in ('parameters', 'parameters_requested', 'parameters_computed'):
        if key in s:
            s[key].update(F['fixtures'][fx].get('parameters', {}))
    for key in ('parameters', 'parameters_requested', 'parameters_computed') if solve else ():
        if key in s:
            s[key].update(F.get('solve_parameters', {}))
    return s


def fixture_settings(F, fx):
    """The shared settings with the fixture's own 'settings' keys on top (FX-AP: ozone_temperature profile_mean, the A′
    reference added by P2 next to the fixed-233 K fixtures)."""
    return dict(F['settings'], **F['fixtures'][fx].get('settings', {}))


def fixture_reduced(settings):
    from ..foundation.top import Domain

    default_top = Domain().top_km
    return settings.get('top_km', default_top) == default_top


def fixture_execution(F, fx, execution):
    """The caller's execution values (profile, launch_cells) with every kernel control of the fixture."""
    spec = F['fixtures'][fx]
    c = config(spec['config'])
    return dict(
        execution,
        kernel_flags=list(c['kernel_flags']),
        block_size=c['block_size'],
        **{name.lower(): bool(spec['stage1'][name]) for name in STAGE1},
    )


def fixture_env(F, fx, base):
    """The caller's environment (caches) of a fixture process."""
    return dict(base, SOSFUSE2_STRATO_ASYNC=str(F['fixtures'][fx]['async']), PYTHONDONTWRITEBYTECODE='1',
                PYTHONUNBUFFERED='1')


def write_run_file(path, execution, settings=None):
    document = dict(run_file=run_file.VERSION, execution=execution)
    if settings is not None:
        document['settings'] = settings
    path.write_text(json.dumps(document))


# ---------------------------------------------------------------- baselines

RECORDS = None  # recording(): None = package baselines (bless modes, --record-baselines); else <out>/records


@contextmanager
def recording(records):
    """Send execution records to `records` (None: the package's own files) until the block ends."""
    global RECORDS
    previous, RECORDS = RECORDS, records  # must not outlive the block (in-process callers, pytest -k / random order)
    try:
        yield
    finally:
        RECORDS = previous


def record(rel):
    """Where an execution record goes. Baseline updates (--bless, --bless-numpy, or --record-baselines in a writable checkout)
    write the package's own files; any other run writes copies under --out/records, so a reference run against an installed, possibly
    read-only package never modifies site-packages. rel is 'baselines/manifest.json', 'baselines/BASELINE_LOG.md' or 'anchors.json'."""
    p = REFERENCE_DATA / rel if RECORDS is None else RECORDS / Path(rel).name
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def manifest():
    p = REFERENCE_DATA / 'baselines/manifest.json'
    return json.loads(p.read_text()) if p.is_file() else dict(schema=1, golden={}, cuda={}, gf=None)


def baseline_npz(rel, digest_):
    p = REFERENCE_DATA / 'baselines' / rel
    if not p.is_file():
        raise CheckError('E_CHECK_BASELINE_MISSING', rel)
    data = p.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest_:
        raise CheckError('E_CHECK_MANIFEST_SHA', rel)
    with np.load(io.BytesIO(data)) as z:
        return {k: z[k] for k in z.files}


def goldens(F, names):
    """NumPy goldens the fixtures need; 'golden': null = fixed canonical CUDA tolerance, no G-P."""
    return sorted({F['fixtures'][fx]['golden'] for fx in names} - {None})


def golden_set(M, names):
    out = {}
    for n in names:
        e = M['golden'].get(n)
        if e is None:
            raise CheckError('E_CHECK_BASELINE_MISSING', f'NumPy golden {n}')
        out[n] = baseline_npz(e['file'], e['sha256'])
    return out


def log_line(text):
    with record('baselines/BASELINE_LOG.md').open('a') as f:
        f.write(f'- {text}\n')


def commit(environ):
    """Source commit recorded with a run: CHECK_SOURCE_COMMIT, else the package's own commit (content_identity.package_info:
    SOSFUSE2_PACKAGE_COMMIT, direct_url.json, or the git checkout that IS this package; never a consumer checkout that merely
    holds an installed copy). None is a valid answer."""
    from sosfuse2.foundation.content_identity import package_info

    return environ.get('CHECK_SOURCE_COMMIT', environ.get('GATE_SOURCE_COMMIT')) or package_info()['package_commit']


def portable(path):
    """Record only the reference file name."""
    return Path(path).name


def load_anchors():
    p = REFERENCE_DATA / 'anchors.json'
    if not p.is_file():
        raise CheckError(
            'E_CHECK_ANCHOR_MISSING',
            'checks/reference_data/anchors.json absent; measure once with --bless --measure-anchors (never auto-initialized)',
        )
    return json.loads(p.read_text())['anchors']


def baselines_writable():
    """True when REFERENCE_DATA/baselines (or, if it does not exist yet, its nearest existing parent) accepts new files."""
    d = REFERENCE_DATA / 'baselines'
    while not d.exists() and d != d.parent:
        d = d.parent
    return os.access(d, os.W_OK)
