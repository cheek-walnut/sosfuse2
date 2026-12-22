"""Units of the shared cache: what belongs together, whether a local copy is complete, and what a listing holds.

A unit is checked, transferred and published as a whole. The path layout is the pipeline's own; cache_store.py
describes it.
"""

import hashlib
import json
import os
import re
import zipfile
from math import prod
from pathlib import Path

from ..precompute.endpoint_identity import DTYPES, PACKED_LAYOUT_VERSION, TRAIL

KINDS = ('geometry', 'attach', 'columns')
STAGE = '.cache_store'  # staging folder inside a local root (same file system)
ITEMSIZE = dict(i8=8, f8=8, u8=8, f4=4, i4=4, u4=4, u2=2, i2=2, u1=1, i1=1)
# Bytes of packed/dirs.bin per byte of an aerosol column of the same endpoints (one f4 per ray).
DIRS_PER_AEROSOL_BYTE = ITEMSIZE[DTYPES['dirs']] * prod(TRAIL['dirs']) // ITEMSIZE['f4']
# Publication order: an endpoints unit before the units that need it, attach markers after every attach npz.
ORDER = ('endpoints', 'aerosol', 'hcache', 'sun', 'attach', 'columns', 'attach_done')

ENDPOINTS = re.compile(r'geometry/endpoints_[0-9a-f]{20}')
ENDPOINTS_TAR = re.compile(r'(geometry/endpoints_[0-9a-f]{20})\.tar')
LEGACY = re.compile(r'(geometry/endpoints_[0-9a-f]{20})/(?:identity\.json|source_height\.json|packed/[^/]+)')
AEROSOL = re.compile(r'(geometry/endpoints_[0-9a-f]{20})/aerosol/[^/]+\.f4(?:\.sha256)?')
HCACHE = re.compile(r'geometry/endpoints_[0-9a-f]{20}/host_cache/[0-9a-f]{64}\.hcache')
SUN = re.compile(r'geometry/host_sun/(?:[^/]+/)+sun_columns\.npz')
ATTACH = re.compile(r'attach/attach_geometry_[0-9a-f]{24}\.npz')
ATTACH_DONE = re.compile(r'attach/attach_[0-9a-f]{16}\.done')
COLUMN = re.compile(r'columns/([0-9a-f]{64})\.(npy|sha256)')


class CacheStoreError(RuntimeError):
    def __init__(self, code, detail=''):
        super().__init__(f'{code}: {detail}' if detail else code)
        self.code = code
        self.detail = detail


class Unit:
    """files/markers: paths relative to a root; fmt 'files' (local or single objects), 'tar' (stored endpoints),
    'legacy' (endpoints stored as loose files by the first fill, read only)."""

    __slots__ = ('key', 'kind', 'files', 'markers', 'requires', 'bytes', 'fmt')

    def __init__(self, key, kind, files, markers=(), requires=None, size=0, fmt='files'):
        self.key, self.kind, self.files, self.markers, self.requires, self.bytes, self.fmt = (
            key,
            kind,
            tuple(files),
            tuple(markers),
            requires,
            size,
            fmt,
        )

    def all(self):
        return self.files + self.markers

    def row(self):
        return dict(
            key=self.key,
            kind=self.kind + ('(legacy)' if self.fmt == 'legacy' else ''),
            files=len(self.all()),
            bytes=self.bytes,
        )


def sha_file(path, chunk=1 << 22):
    """Hex SHA-256 of a file read in blocks."""
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(chunk), b''):
            h.update(block)
    return h.hexdigest()


def _zip_ok(path, members):
    try:
        with zipfile.ZipFile(path) as z:
            names = set(z.namelist())
    except (OSError, zipfile.BadZipFile, ValueError):
        return False
    return set(members) <= names


def _hcache_ok(path):
    try:
        with open(path, 'rb') as f:
            line = f.readline(1 << 20)
        header = json.loads(line)
        return os.path.getsize(path) == len(line) + int(header['size'])
    except (OSError, ValueError, KeyError, TypeError):
        return False


def endpoints_unit(root, key):
    """(Unit, None) if the endpoints folder is a complete build, else (None, reason)."""
    d = root / key
    packed = d / 'packed'
    if d.is_symlink() or packed.is_symlink():
        return None, 'symlink'
    for name in ('identity.json', 'source_height.json', 'packed/complete.json', 'packed/layout.json'):
        if (d / name).is_symlink() or not (d / name).is_file():
            return None, 'incomplete: no ' + name
    try:
        marker = json.loads((packed / 'complete.json').read_text())
        height = json.loads((d / 'source_height.json').read_text())
        if not isinstance(height, dict) or 'height' not in height:
            return None, 'incomplete: endpoint metadata'
        layout = json.loads((packed / 'layout.json').read_text())
        if not isinstance(layout, dict) or layout.get('version') != PACKED_LAYOUT_VERSION:
            return None, 'incomplete: layout version'
        counts = [layout[k] for k in ('cells', 'rays', 'edges')]
        if any(type(n) is not int or n < 0 for n in counts) or counts[0] == 0:
            return None, 'incomplete: endpoint counts'
        cells, rays, edges = counts
        if any(marker[k] != layout[k] for k in ('cells', 'rays', 'edges')):
            return None, 'incomplete: completion counts'
        sizes = dict(cell_off=cells + 1, starts=cells, targets=cells, edge_off=rays + 1, edges=edges)
        shapes = {k: [sizes.get(k, rays), *TRAIL.get(k, ())] for k in DTYPES}
        if layout['dtypes'] != DTYPES or layout['shapes'] != shapes:
            return None, 'incomplete: packed arrays'
        for key_name, shape in shapes.items():
            file = packed / (key_name + '.bin')
            if file.is_symlink() or not file.is_file() or file.stat().st_size != prod(shape) * ITEMSIZE[DTYPES[key_name]]:
                return None, 'incomplete: size ' + key_name
        journal = packed / 'journal.jsonl'
        if journal.is_symlink() or not journal.is_file():
            return None, 'incomplete: journal'
        with journal.open() as stream:
            rows = 0
            for line in stream:
                json.loads(line)
                rows += 1
            if rows != cells:
                return None, 'incomplete: journal counts'
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return None, f'incomplete: layout {type(exc).__name__}'
    files = ['identity.json', 'source_height.json'] + sorted(
        ['packed/layout.json', 'packed/journal.jsonl'] + [f'packed/{k}.bin' for k in DTYPES]
    )
    rel = [f'{key}/{f}' for f in files]
    size = sum((root / f).stat().st_size for f in rel) + (packed / 'complete.json').stat().st_size
    return Unit(key, 'endpoints', rel, [f'{key}/packed/complete.json'], size=size), None


def _column_unit(rel):
    if m := AEROSOL.fullmatch(rel):
        key = rel.removesuffix('.sha256')
        return Unit(key, 'aerosol', [key], [key + '.sha256'], requires=m.group(1))
    if m := COLUMN.fullmatch(rel):
        key = f'columns/{m.group(1)}'
        return Unit(key, 'columns', [key + '.npy'], [key + '.sha256'])
    return None


def payload_digest(path):
    """Hex SHA-256 of a regular file as marker bytes, or None for a missing file or a symlink."""
    try:
        if path.is_file() and not path.is_symlink():
            return sha_file(path).encode('ascii')
    except FileNotFoundError:
        pass
    return None


def marker_bytes(path):
    """Contents of a checksum marker as stored, or None for a missing file or a symlink."""
    try:
        if path.is_file() and not path.is_symlink():
            return path.read_bytes()
    except FileNotFoundError:
        pass
    return None


def pair_digest(payload, marker):
    """The digest of a column payload whose marker agrees with its bytes, else None."""
    data = marker_bytes(marker)
    return data.strip() if data is not None and payload_digest(payload) == data.strip() else None


def aerosol_size_ok(endpoints, payload):
    """Whether an aerosol column has one value per ray of the endpoints folder it belongs to."""
    try:
        rays = json.loads((endpoints / 'packed/layout.json').read_text())['rays']
        return type(rays) is int and rays >= 0 and payload.stat().st_size == rays * ITEMSIZE['f4']
    except (OSError, ValueError, KeyError, TypeError):
        return False


def single_issue(kind, path):
    """Why a unit of one file is incomplete, or None."""
    if path.is_symlink() or not path.is_file():
        return 'incomplete: file'
    if kind == 'hcache' and not _hcache_ok(path):
        return 'incomplete: envelope'
    if kind == 'sun' and not _zip_ok(path, ('h.npy', 'x.npy', 'col.npy')):
        return 'incomplete: zip'
    if kind == 'attach' and not _zip_ok(path, ('offsets.npy', 'suncol.npy')):
        return 'incomplete: zip'
    return None


def _temporary(name):
    return name.endswith(('.lock', '.tmp', '.partial')) or '.tmp.' in name


def _scan_file(root, rel_dir, name, units):
    rel = f'{rel_dir}/{name}'
    path = root / rel
    if _temporary(name):
        return None, 'lock/tmp'
    if path.is_symlink():
        return None, 'symlink'
    if rel_dir.startswith('geometry/endpoints_') and rel_dir.count('/') == 1:
        return None, None  # identity/source_height belong to the endpoints unit
    if u := _column_unit(rel):
        if rel in u.markers:
            return None, None
        side = root / u.markers[0]
        try:
            if u.requires in units and not aerosol_size_ok(root / u.requires, path):
                return None, 'incomplete: aerosol length'
            if pair_digest(path, side) is None:
                return None, 'incomplete: checksum'
            u.bytes = path.stat().st_size + side.stat().st_size
            return u, None
        except OSError:
            return None, 'incomplete: checksum'
    for pattern, kind in ((HCACHE, 'hcache'), (SUN, 'sun'), (ATTACH, 'attach'), (ATTACH_DONE, 'attach_done')):
        if pattern.fullmatch(rel):
            if why := single_issue(kind, path):
                return None, why
            if kind == 'attach_done':
                return Unit(rel, kind, [], [rel], size=path.stat().st_size), None
            return Unit(rel, kind, [rel], size=path.stat().st_size), None
    return None, 'unknown'


def scan(root):
    """Complete units under a local root: ({key: Unit}, [(path, reason)] for what was left out)."""
    root = Path(root)
    units = {}
    skipped = []
    if not root.is_dir():
        raise CacheStoreError('E_CACHE_LOCAL_ROOT', f'not a directory: {root}')
    for kind in KINDS:
        top = root / kind
        if not top.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(top):
            here = Path(dirpath)
            rel_dir = here.relative_to(root).as_posix()
            if rel_dir == 'geometry':
                for name in [n for n in dirnames if n.startswith('endpoints_')]:
                    key = f'geometry/{name}'
                    if not ENDPOINTS.fullmatch(key):
                        skipped.append((key, 'name'))
                        continue
                    unit, why = endpoints_unit(root, key)
                    if unit:
                        units[key] = unit
                    else:
                        skipped.append((key, why))
            # never descend into lease markers, attach overlays or our own staging
            dirnames[:] = sorted(
                n for n in dirnames if n not in ('users', 'packed', STAGE) and not n.startswith('overlay-')
            )
            for name in sorted(filenames):
                unit, why = _scan_file(root, rel_dir, name, units)
                if unit:
                    units[unit.key] = unit
                elif why:
                    skipped.append((f'{rel_dir}/{name}', why))
    return units, skipped


def group_remote(files, dups=()):
    """Units of a store listing {rel path: bytes}. Endpoints: the tar object (fmt 'tar'), else a complete legacy loose
    folder (fmt 'legacy'). Units touching a duplicated object (Drive allows two files of one name) are left out."""
    units = {}
    legacy = {}
    for rel in sorted(files):
        if m := ENDPOINTS_TAR.fullmatch(rel):
            units[m.group(1)] = Unit(m.group(1), 'endpoints', [rel], size=files[rel], fmt='tar')
        elif (m := LEGACY.fullmatch(rel)) and not _temporary(rel.rpartition('/')[2]):
            legacy.setdefault(m.group(1), []).append(rel)
        elif u := _column_unit(rel):
            if rel in u.files and u.markers[0] in files:
                u.bytes = files[rel] + files[u.markers[0]]
                units[u.key] = u
        elif HCACHE.fullmatch(rel):
            units[rel] = Unit(rel, 'hcache', [rel], size=files[rel])
        elif SUN.fullmatch(rel):
            units[rel] = Unit(rel, 'sun', [rel], size=files[rel])
        elif ATTACH.fullmatch(rel):
            units[rel] = Unit(rel, 'attach', [rel], size=files[rel])
        elif ATTACH_DONE.fullmatch(rel):
            units[rel] = Unit(rel, 'attach_done', [], [rel], size=files[rel])
    for key, rels in legacy.items():
        marker = key + '/packed/complete.json'
        if key in units or not {
            marker,
            key + '/identity.json',
            key + '/source_height.json',
            key + '/packed/layout.json',
        } <= set(rels):
            continue
        units[key] = Unit(
            key, 'endpoints', [f for f in rels if f != marker], [marker], size=sum(files[f] for f in rels), fmt='legacy'
        )
    return {k: u for k, u in units.items() if not set(u.all()) & set(dups)}


def select(units, keys):
    """keys None = all; else each key names a unit or a folder prefix ('geometry/endpoints_<sig>' takes its aerosol
    and host_cache units too). A key that matches nothing is E_CACHE_KEY_UNKNOWN."""
    if keys is None:
        return dict(units)
    out = {}
    for k in keys:
        k = k.strip('/').removesuffix('.tar')
        hit = {
            u: units[u]
            for u in units
            if u == k or u.startswith(k + '/') or (k.startswith('columns/') and u == k.removesuffix('.npy'))
        }
        if not hit:
            raise CacheStoreError('E_CACHE_KEY_UNKNOWN', k)
        out.update(hit)
    return out


def ordered(units):
    return sorted(units.values(), key=lambda u: (ORDER.index(u.kind), u.key))
