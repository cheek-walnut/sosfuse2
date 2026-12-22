"""Pull store units into a local mirror: download beside it, check every unit again, then publish.

Publication uses the pipeline's own locks or no-clobber hard links. A file the mirror already has is never replaced.
"""

import contextlib
import errno
import fcntl
import os
import shutil
import time
import uuid
from pathlib import Path

from . import cache_transfer
from .cache_transfer import redact_connections, say, store_remote
from .cache_units import (
    KINDS,
    STAGE,
    CacheStoreError,
    aerosol_size_ok,
    endpoints_unit,
    group_remote,
    ordered,
    pair_digest,
    scan,
    select,
    single_issue,
)


@contextlib.contextmanager
def flocked(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'a') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def _link(src, dst):
    """No-clobber atomic publication: 'published' or 'present'."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
        return 'published'
    except FileExistsError:
        return 'present'


def publish(u, stage, root):
    """One staged, re-checked unit into the mirror under the pipeline's own locks. Returns 'published', 'present' or
    an E_CACHE_* code (left out, nothing replaced)."""
    if u.kind == 'endpoints':
        sig = u.key.split('endpoints_', 1)[1]
        dst = root / u.key
        # Builder lock of solve/ray_geometry_cpu.py (every build and completeness check of this signature holds it).
        with flocked(root / 'geometry' / (sig + '.lock')):
            if dst.is_symlink() or (dst / 'packed').is_symlink() or (dst.exists() and not dst.is_dir()):
                return 'E_CACHE_LOCAL_PARTIAL'
            if (dst / 'packed/complete.json').exists():
                # The marker alone is not a build: a mirror that lost layout.json or an array fails when it is opened.
                return 'present' if endpoints_unit(root, u.key)[0] else 'E_CACHE_LOCAL_PARTIAL'
            if (dst / 'packed').exists():
                return 'E_CACHE_LOCAL_PARTIAL'
            for name in ('identity.json', 'source_height.json'):
                source, target = stage / u.key / name, dst / name
                if target.is_symlink() or (target.exists() and not target.is_file()):
                    return 'E_CACHE_LOCAL_PARTIAL'
                if target.exists() and target.read_bytes() != source.read_bytes():
                    return 'E_CACHE_CONFLICT'
            for name in ('identity.json', 'source_height.json'):
                source, target = stage / u.key / name, dst / name
                if _link(source, target) == 'present' and target.read_bytes() != source.read_bytes():
                    return 'E_CACHE_CONFLICT'
            os.rename(stage / u.key / 'packed', dst / 'packed')  # the whole build appears at once, complete.json inside
        return 'published'
    if u.kind in ('columns', 'aerosol'):
        payload, side = u.files[0], u.markers[0]
        if u.kind == 'aerosol':
            if not endpoints_unit(root, u.requires)[0]:
                return 'E_CACHE_ORPHAN'
            if not aerosol_size_ok(root / u.requires, stage / payload):
                return 'E_CACHE_STAGED_INCOMPLETE'
        incoming = pair_digest(stage / payload, stage / side)
        if incoming is None:
            return 'E_CACHE_STAGED_INCOMPLETE'
        path, marker = root / payload, root / side
        with flocked(root / (u.key + '.lock')):
            if path.exists() or marker.exists() or path.is_symlink() or marker.is_symlink():
                previous = pair_digest(path, marker)
                if previous is None:
                    return 'E_CACHE_LOCAL_PARTIAL'
                return 'present' if previous == incoming else 'E_CACHE_CONFLICT'
            os.replace(stage / side, marker)
            os.replace(stage / payload, path)
        return 'published'
    (f,) = u.all()
    if u.kind == 'hcache' and (root / f).parent.parent.is_symlink():
        return 'E_CACHE_LOCAL_PARTIAL'
    result = _link(stage / f, root / f)
    if result == 'present' and single_issue(u.kind, root / f):
        return 'E_CACHE_LOCAL_PARTIAL'
    return result


def pull(root, keys=None, remote=None, legacy=False):
    """Download the selected store units the mirror lacks, check them, publish them. Locks are never transferred;
    legacy loose endpoints folders only with legacy=True."""
    root = Path(root).resolve()
    remote = store_remote(remote)
    for k in KINDS:
        (root / k).mkdir(parents=True, exist_ok=True)
    have, dups = cache_transfer.remote_listing(remote)
    stored = group_remote(have)
    usable = {k: u for k, u in stored.items() if legacy or u.fmt != 'legacy'}
    chosen = select(usable, keys)
    for u in chosen.values():
        if set(u.all()) & dups:
            raise CacheStoreError('E_CACHE_DUPLICATE', u.key)
    local, _ = scan(root)
    need = {}
    for key, u in chosen.items():
        if key in local:
            continue
        if u.requires and u.requires not in local and u.requires not in chosen:
            need[key] = 'orphan'
            continue
        need[key] = u
    stage = root / STAGE / f'pull-{os.getpid()}-{uuid.uuid4().hex[:8]}'
    stage.mkdir(parents=True)
    results = {k: 'E_CACHE_ORPHAN' for k, v in need.items() if v == 'orphan'}
    todo = {k: v for k, v in need.items() if v != 'orphan'}
    seconds = 0.0
    rels = []
    try:
        t0 = time.monotonic()
        for u in ordered(todo):
            if u.fmt != 'tar':
                continue
            try:
                cache_transfer.stream_tar(remote, u.key, stage)
            except CacheStoreError as exc:
                results[u.key] = exc.code
                shutil.rmtree(stage / u.key, ignore_errors=True)
            except OSError as exc:
                results[u.key] = 'E_CACHE_DISK_FULL' if exc.errno == errno.ENOSPC else 'E_CACHE_LOCAL_IO'
                shutil.rmtree(stage / u.key, ignore_errors=True)
        seconds += time.monotonic() - t0
        rels = [f for u in ordered(todo) if u.fmt != 'tar' for f in u.all()]
        try:
            seconds += cache_transfer.copy_files(remote, stage, rels, root / STAGE)
        except OSError as exc:
            raise CacheStoreError(
                'E_CACHE_DISK_FULL' if exc.errno == errno.ENOSPC else 'E_CACHE_LOCAL_IO', type(exc).__name__
            ) from None
        staged, _ = scan(stage)
        for u in ordered(todo):
            if u.key in results:
                continue
            if u.key not in staged:
                results[u.key] = 'E_CACHE_STAGED_INCOMPLETE'
                continue
            try:
                results[u.key] = publish(u, stage, root)
            except OSError as exc:
                results[u.key] = 'E_CACHE_DISK_FULL' if exc.errno == errno.ENOSPC else 'E_CACHE_LOCAL_IO'
    finally:
        shutil.rmtree(stage, ignore_errors=True)
        with contextlib.suppress(OSError):
            (root / STAGE).rmdir()
    codes = sorted({v for v in results.values() if v.startswith('E_')})
    row = dict(
        event='pull',
        root=str(root),
        remote=redact_connections(remote, remote=True),
        selected=len(chosen),
        already_local=len(chosen) - len(need),
        published=sum(v == 'published' for v in results.values()),
        present=sum(v == 'present' for v in results.values()),
        files=len(rels) + sum(u.fmt == 'tar' for u in todo.values()),
        bytes=sum(u.bytes for u in todo.values()),
        seconds=round(seconds, 2),
        codes=codes,
        failed={k: v for k, v in results.items() if v.startswith('E_')},
        legacy_skipped=sorted(k for k, u in stored.items() if u.fmt == 'legacy' and not legacy),
    )
    say(**row)
    return row
