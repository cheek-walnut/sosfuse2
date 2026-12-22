"""The stored form of an endpoints unit: one deterministic tar whose first member is its content manifest."""

import hashlib
import io
import json
import re
import tarfile
from pathlib import Path

from .cache_units import CacheStoreError, sha_file

FORMAT = 'sky-cache-endpoints/1'
MANIFEST = 'MANIFEST.json'
MEMBER = re.compile(r'(identity\.json|source_height\.json|packed/[A-Za-z0-9_.-]+)')


def manifest(root, u):
    """Content manifest of a complete local endpoints unit: [rel inside the key, bytes, sha256] per file."""
    rows = [[f[len(u.key) + 1 :], (Path(root) / f).stat().st_size, sha_file(Path(root) / f)] for f in u.all()]
    rows.sort(key=lambda r: (r[0] == 'packed/complete.json', r[0]))
    content = hashlib.sha256(json.dumps(rows).encode()).hexdigest()
    return dict(format=FORMAT, key=u.key, files=rows, content_sha256=content)


def matches_required(stored, required):
    """Whether a stored manifest holds every required member with the same bytes."""
    # Older archives may also contain unrelated files from the packed folder.
    members = {name: (size, digest) for name, size, digest in stored['files']}
    return all(members.get(name) == (size, digest) for name, size, digest in required['files'])


def _info(name, size):
    t = tarfile.TarInfo(name)
    t.size = size
    t.mode = 0o644
    t.mtime = 0
    t.uid = t.gid = 0
    t.uname = t.gname = ''
    return t


def write_tar(root, u, m, out):
    """Deterministic tar: MANIFEST.json, then the files in manifest order; each file re-hashed while written
    (E_CACHE_LOCAL_CHANGED if it no longer matches)."""
    body = (json.dumps(m, indent=1) + '\n').encode()
    with tarfile.open(out, 'w', format=tarfile.USTAR_FORMAT) as t:
        t.addfile(_info(MANIFEST, len(body)), io.BytesIO(body))
        for rel, size, digest in m['files']:
            h = hashlib.sha256()

            class Hashing(io.RawIOBase):
                def __init__(self, f):
                    self.f = f

                def read(self, n=-1):
                    b = self.f.read(n)
                    h.update(b)
                    return b

            with open(Path(root) / u.key / rel, 'rb') as f:
                t.addfile(_info(rel, size), Hashing(f))
            if h.hexdigest() != digest:
                raise CacheStoreError('E_CACHE_LOCAL_CHANGED', f'{u.key}/{rel} changed while packed')


def _manifest_json(data):
    """MANIFEST.json bytes -> manifest; format, member names and content_sha256 checked."""
    try:
        m = json.loads(data)
    except ValueError:
        raise CacheStoreError('E_CACHE_MANIFEST', 'manifest is not JSON') from None
    try:
        names = [r[0] for r in m['files']]
    except (KeyError, TypeError, IndexError):
        raise CacheStoreError('E_CACHE_MANIFEST', 'manifest files') from None
    if not (isinstance(m['files'], list) and m['files']):
        raise CacheStoreError('E_CACHE_MANIFEST', 'manifest files')
    for row in m['files']:  # [name, bytes, sha256]: extract_tar unpacks three fields and compares the last two
        if not (
            isinstance(row, list)
            and len(row) == 3
            and type(row[1]) is int
            and row[1] >= 0
            and isinstance(row[2], str)
            and re.fullmatch('[0-9a-f]{64}', row[2])
        ):
            raise CacheStoreError('E_CACHE_MANIFEST', 'manifest row is not [name, bytes, sha256]')
    if (
        m.get('format') != FORMAT
        or hashlib.sha256(json.dumps(m.get('files')).encode()).hexdigest() != m.get('content_sha256')
        or not all(isinstance(n, str) and MEMBER.fullmatch(n) and '..' not in n for n in names)
        or len(set(names)) != len(names)
    ):
        raise CacheStoreError('E_CACHE_MANIFEST', 'manifest format, names or content_sha256 mismatch')
    return m


def read_manifest(head):
    """Manifest from the first bytes of a stored endpoints tar (its first member)."""
    try:
        with tarfile.open(fileobj=io.BytesIO(head), mode='r|') as t:
            first = t.next()
            if first is None or first.name != MANIFEST or not first.isfile():
                raise ValueError('first member')
            data = t.extractfile(first).read()
    except (tarfile.TarError, ValueError, OSError) as exc:
        raise CacheStoreError('E_CACHE_MANIFEST', f'unreadable manifest ({type(exc).__name__})') from None
    return _manifest_json(data)


def extract_tar(stream, key, dst):
    """Stored endpoints tar -> dst/<key>/..., every member checked against the manifest (name, size, sha256) before
    the caller publishes it. Raises CacheStoreError E_CACHE_MANIFEST / E_CACHE_STAGED_INCOMPLETE."""
    seen = set()
    want = None
    try:
        with tarfile.open(fileobj=stream, mode='r|') as t:
            for i, member in enumerate(t):
                if i == 0:
                    if member.name != MANIFEST or not member.isfile():
                        raise CacheStoreError('E_CACHE_MANIFEST', 'first member')
                    m = _manifest_json(t.extractfile(member).read())
                    if m.get('key') != key:
                        raise CacheStoreError('E_CACHE_MANIFEST', 'manifest of another key')
                    want = {rel: (size, digest) for rel, size, digest in m['files']}
                    continue
                rel = member.name
                if rel not in want or rel in seen or not member.isfile() or member.size != want[rel][0]:
                    raise CacheStoreError('E_CACHE_STAGED_INCOMPLETE', f'unexpected member {rel[:80]}')
                out = dst / key / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                h = hashlib.sha256()
                src = t.extractfile(member)
                with open(out, 'wb') as f:
                    for block in iter(lambda: src.read(1 << 22), b''):
                        h.update(block)
                        f.write(block)
                if h.hexdigest() != want[rel][1]:
                    raise CacheStoreError('E_CACHE_STAGED_INCOMPLETE', f'sha256 {rel[:80]}')
                seen.add(rel)
            if want is None or seen != set(want):
                raise CacheStoreError('E_CACHE_STAGED_INCOMPLETE', f'{len(seen)} of {len(want or ())} members')
    except tarfile.TarError as exc:
        raise CacheStoreError('E_CACHE_STAGED_INCOMPLETE', f'tar {type(exc).__name__}') from None
    return m
