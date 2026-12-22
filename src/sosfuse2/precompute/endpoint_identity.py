"""Geometry rules for the sosfuse2 two-layer COMMON endpoint cache.

The common-layer signature hashes THIS file instead of the whole
geometry or bundle module, so timer edits, packing speed-ups and
documentation changes no longer invalidate the ~0.87 GB common layer.

Bump VERSION (and re-run the local test) when any of solve/ray_geometry.py,
solve/endpoint_cells.py, solve/ray_bundle.py and precompute/packed_cache.py change the following:
  * endpoint generation in pack(): probe.boundaries, the extra shell crossings
    PACK_EXTRA_SHELLS_KM, the sort, the lower flag, end cell index/fraction,
    hits_ground (EARTH_RADIUS_KM + GROUND_TOLERANCE_KM);
  * the incoming quadrature call in TransientGeometry.cell (radius factor 4.);
  * the CSR rules (keep diff>0, empty ray = single 0.0, uint16 lower bits,
    uint32 edge offsets) or the packed layout (FIELDS/DTYPES/TRAIL/layout v3);
  * the column quadrature (Gauss-Legendre COLUMN_GL_ORDER) or which end_col
    column depends on the scale height.
Pure refactors preserving the cached layout and values within preparation tolerance do not need a bump.
The pack metadata also records product source identities.

check() is a cheap drift guard: it compares these constants with the live
geometry module and fails with E_GEOMETRY_INPUT_DRIFT; it cannot prove
numerical equivalence (checked separately at rtol 1e-3), so the bump rule above still applies.
"""

import hashlib
import inspect
import re
import json

from ..foundation import content_identity as source_identity, dependencies, paths

VERSION = 'sosfuse2-geometry-identity-6'
SIGNATURE_VERSION = 7  # v7 also identifies all endpoint-generation sources
EARTH_RADIUS_KM = 6371.0
GROUND_TOLERANCE_KM = 1e-5
PACK_EXTRA_SHELLS_KM = (10.0, 25.0, 40.0)
INCOMING_RADIUS_FACTOR = 4.0
COLUMN_GL_ORDER = 24
HEIGHT_DEPENDENT_END_COLUMNS = (1,)  # aerosol; 0 Rayleigh, 2 ozone, 3 NO2 and 4 O4 are fixed across scale heights
CSR = dict(
    keep='diff>0',
    empty_ray='single 0.0',
    lower='uint16, bit i = lower of i-th kept interval',
    edge_offset='uint32 global',
    kernel_skip='<=1e-8',
)
PACKED_LAYOUT_VERSION = 3
FIELDS = ('starts', 'targets', 'dirs', 'weights', 'edge_off', 'edges', 'lower', 'end_j', 'end_f', 'end_col', 'hits')
DTYPES = dict(
    cell_off='i8',
    starts='f8',
    targets='f8',
    dirs='f8',
    weights='f4',
    edge_off='u4',
    edges='f8',
    lower='u2',
    end_j='i4',
    end_f='f4',
    end_col='f4',
    hits='u1',
)
TRAIL = dict(starts=(3,), targets=(3, 3), dirs=(3,), end_col=(5,))
AEROSOL_COLUMN = dict(path='aerosol/H_<float.hex(height)>.f4', dtype='f4', replaces='end_col[:,1]')
# Upstream inputs that still generate the endpoints.
UPSTREAM = dependencies.files('endpoint_upstream')
ROOT = paths.PKG  # Resolve the upstream source paths relative to the package.


def check(gm):
    """Fail if solve/ray_geometry.py visibly drifted from the constants above."""
    problems = []
    if tuple(gm.FIELDS) != FIELDS:
        problems.append('FIELDS')
    if dict(gm.DTYPES) != DTYPES:
        problems.append('DTYPES')
    if dict(gm.TRAIL) != TRAIL:
        problems.append('TRAIL')

    # The needles are compared with all whitespace removed, so a formatter pass is not drift; their numeric spellings are
    # the formatted ones (10.0, 6371.0, 4.0).
    def squeeze(source):
        return re.sub(r'\s+', '', source)

    pack = squeeze(inspect.getsource(gm.pack))
    cell = squeeze(inspect.getsource(gm.TransientGeometry.cell))
    column = squeeze(inspect.getsource(gm.aerosol_column))
    csr = squeeze(inspect.getsource(gm._csr_vector))
    for needle, text, name in (
        ("forheightingetattr(old,'domain',Domain()).extra_shells:", pack, 'pack shells'),
        ('integrate(p,d,old,24,', pack, 'pack columns'),
        ('re<6371.0+1e-5', pack, 'hits_ground'),
        ('4.0,True)', cell, 'incoming radius factor'),
        ('leggauss(24)', column, 'column quadrature'),
        ('np.diff(edges,axis=1)>0', csr, 'CSR keep'),
        ("flags.astype('u2')", csr, 'CSR flags'),
    ):
        if needle not in text:
            problems.append(name)
    if problems:
        raise RuntimeError(
            'E_GEOMETRY_INPUT_DRIFT: '
            + ', '.join(problems)
            + ' (update sosfuse2/precompute/endpoint_identity.py and bump VERSION)'
        )


def _grid(s):
    """Common-layer identity: grid + quadrature counts + geometry rules file + upstream hashes; no scale height."""
    files = {'sosfuse2/' + name: source_identity.file_sha(ROOT / name) for name in UPSTREAM}
    for name in dependencies.files('endpoint_identity'):
        path = paths.PKG / name
        files[paths.rel(path)] = source_identity.file_sha(path)
    from ..foundation.top import Domain

    content: dict[str, object] = dict(
        domain=getattr(s.geo, 'domain', getattr(getattr(s, 'kernel', None), 'domain', Domain())).identity(),
        h=s.geo.h.tolist(),
        chi=s.geo.chi.tolist(),
        cfg=s.geo.cfg,
        version=SIGNATURE_VERSION,
        identity_version=VERSION,
        layer='common: all endpoint arrays; end_col[:,1] replaced per scale height',
        files=files,
    )
    from ..atmosphere.slant_columns import molecular

    content['minor_profiles'] = [molecular(None, k) for k in (2, 3)]
    return content


def grid_identity(endpoint):
    """Solar and ground columns have their own integration rules."""
    return {k: v for k, v in endpoint.items() if k != 'column_method'}


def identity(s):
    from ..atmosphere.slant_columns import identity as column_identity

    content = _grid(s)
    content['column_method'] = column_identity(s.ctx.columns.main_method)
    return _signature(content)


def _signature(content):
    return content, hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()[:20]
