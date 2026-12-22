"""Push the complete units of a local root to the shared store.

The store never replaces an object. Endpoint tars go first, then single files, then markers, so an interrupted push
leaves only units that a reader sees as incomplete and the next push finishes.
"""

import errno
import shutil
import tempfile
import time
import uuid
from pathlib import Path

from ..foundation import paths
from . import cache_transfer
from .cache_archive import manifest, matches_required, write_tar
from .cache_transfer import redact_connections, say, store_remote
from .cache_units import (
    DIRS_PER_AEROSOL_BYTE,
    CacheStoreError,
    group_remote,
    marker_bytes,
    ordered,
    payload_digest,
    scan,
)

DISK_MARGIN = 64 << 20


def _endpoint_to_send(root, remote, u, have):
    m = manifest(root, u)
    if u.key + '.tar' not in have:
        return m
    if not matches_required(cache_transfer.remote_manifest(remote, u.key), m):
        raise CacheStoreError('E_CACHE_CONFLICT', 'stored tar has another manifest')
    return None


def _column_to_send(root, remote, u, have, units, stored):
    payload, side = u.files[0], u.markers[0]
    data = marker_bytes(root / side)
    if data is None:
        raise CacheStoreError('E_CACHE_CONFLICT', 'local column marker disappeared')
    if u.kind == 'aerosol' and u.requires not in units:
        parent = stored[u.requires]
        if parent.fmt == 'tar':
            remote_sizes = {f: size for f, size, _ in cache_transfer.remote_manifest(remote, parent.key)['files']}
            dirs_size = remote_sizes.get('packed/dirs.bin')
        else:
            dirs_size = have.get(f'{parent.key}/packed/dirs.bin')
        if dirs_size is None or dirs_size != DIRS_PER_AEROSOL_BYTE * (root / payload).stat().st_size:
            raise CacheStoreError('E_CACHE_CONFLICT', 'aerosol length differs from the stored endpoints')
    return data, payload not in have and side not in have


def _single_to_send(root, u, have):
    f = u.all()[0]
    if f not in have:
        return f
    if have[f] != (root / f).stat().st_size:
        raise CacheStoreError('E_CACHE_CONFLICT', f'stored size {have[f]} != local {(root / f).stat().st_size}')
    return None


class _Push:
    """One push: the files to send, the units sent or held back, and why.

    The methods run in the order of push(). Each reads the store at most once per object it has to check.
    """

    def __init__(self, root, remote, work, units, have, dups):
        self.root, self.remote, self.work = root, remote, work
        self.units, self.have, self.dups = units, have, dups
        self.tars = []  # (endpoints unit, manifest)
        self.content, self.markers = [], []  # paths of single files, markers last
        self.verify = {}  # column units of which the store already holds a part
        self.column_markers = {}  # local marker bytes per column key
        self.hashed = set()  # column keys whose stored payload this push has read back and hashed
        self.sent, self.orphans, self.conflicts = [], [], []
        self.tar_bytes = {}
        self.seconds = 0.0

    def refuse(self, key, why, code='E_CACHE_CONFLICT'):
        self.conflicts.append(dict(key=key, code=code, detail=why))

    def _copy(self, src, dst, rels):
        self.seconds += cache_transfer.copy_files(src, dst, rels, self.work)

    def plan(self):
        """Compare every local unit with the store listing."""
        root, remote, have, dups = self.root, self.remote, self.have, self.dups
        stored = group_remote(have, dups)
        for u in ordered(self.units):
            if u.requires and u.requires not in self.units and u.requires not in stored:
                self.orphans.append(u.key)
                continue
            if set(u.all()) & dups or (u.kind == 'endpoints' and u.key + '.tar' in dups):
                self.refuse(u.key, 'store lists this object twice', 'E_CACHE_DUPLICATE')
                continue
            try:
                if u.kind == 'endpoints':
                    m = _endpoint_to_send(root, remote, u, have)
                    if m is not None:
                        self.tars.append((u, m))
                elif u.kind in ('columns', 'aerosol'):
                    data, send = _column_to_send(root, remote, u, have, self.units, stored)
                    self.column_markers[u.key] = data
                    if send:
                        self.content.append(u.files[0])
                        self.markers.append(u.markers[0])
                        self.sent.append(u.key)
                    else:
                        self.verify[u.key] = u
                else:
                    f = _single_to_send(root, u, have)
                    if f is not None:
                        (self.markers if u.kind == 'attach_done' else self.content).append(f)
                        self.sent.append(u.key)
            except CacheStoreError as exc:
                self.refuse(u.key, exc.detail, exc.code)

    def verify_columns(self):
        """Check the columns the store holds in part or whole, with one transfer for every stored file needed."""
        if not self.verify:
            return
        have = self.have
        self.work.mkdir(parents=True, exist_ok=True)
        got = Path(tempfile.mkdtemp(prefix='verify-', dir=self.work))
        try:
            # A stored marker is compared alone: markers are published only after their payload was checked
            # (publish_markers), and pull() checks every pair again. Only a payload stored without its marker is read.
            need = [u.markers[0] if u.markers[0] in have else u.files[0] for u in self.verify.values()]
            self._copy(self.remote, got, need)
            for u in self.verify.values():
                payload, side = u.files[0], u.markers[0]
                digest = self.column_markers[u.key].strip()
                if side in have:
                    marker = marker_bytes(got / side)
                    if marker is None or marker.strip() != digest:
                        self.refuse(u.key, 'stored sha256 marker differs')
                    elif payload not in have:
                        self.content.append(payload)
                        self.sent.append(u.key)
                    elif have[payload] != (self.root / payload).stat().st_size:
                        self.refuse(u.key, 'stored column payload size differs')
                elif payload_digest(got / payload) != digest:
                    self.refuse(u.key, 'stored column payload differs')
                else:
                    self.hashed.add(u.key)
                    self.markers.append(side)
                    self.sent.append(u.key)
        finally:
            shutil.rmtree(got, ignore_errors=True)

    def _upload_tar(self, u, m):
        up = self.work / f'up-{uuid.uuid4().hex[:8]}'
        try:
            (up / 'geometry').mkdir(parents=True)
            if shutil.disk_usage(up).free < u.bytes + DISK_MARGIN:
                raise CacheStoreError('E_CACHE_DISK_LOW', f'{u.bytes} bytes for {u.key}.tar')
            try:
                write_tar(self.root, u, m, up / (u.key + '.tar'))
            except OSError as exc:
                raise CacheStoreError(
                    'E_CACHE_DISK_FULL' if exc.errno == errno.ENOSPC else 'E_CACHE_LOCAL_IO', type(exc).__name__
                ) from None
            t0 = time.time()
            self._copy(up, self.remote, [u.key + '.tar'])
            self.tar_bytes[u.key] = (up / (u.key + '.tar')).stat().st_size
            say(
                event='tar_uploaded',
                key=u.key,
                bytes=self.tar_bytes[u.key],
                start_unix=round(t0, 2),
                end_unix=round(time.time(), 2),
            )
        finally:
            shutil.rmtree(up, ignore_errors=True)

    def upload_tars(self):
        for u, m in self.tars:
            try:
                self._upload_tar(u, m)
            except CacheStoreError as exc:
                if exc.code in ('E_CACHE_RCLONE', 'E_CACHE_RCLONE_TIMEOUT'):
                    raise
                self.refuse(u.key, exc.detail, exc.code)
                continue
            # Two pushes of one new key at once: the store keeps one tar; ours must be the one now stored.
            try:
                now = cache_transfer.remote_manifest(self.remote, u.key)
            except CacheStoreError as exc:
                self.refuse(u.key, exc.detail, exc.code)
                continue
            if matches_required(now, m):
                self.sent.append(u.key)
            else:
                self.refuse(u.key, 'another copy was stored first')

    def hold_back_dependents(self):
        """A unit stays behind with its endpoints build when that build's tar did not reach the store in this push or
        the stored tar was refused (another manifest, an unreadable one, a duplicate)."""
        unstored = ({u.key for u, _ in self.tars} - set(self.sent)) | {c['key'] for c in self.conflicts}
        for u in ordered(self.units):
            if u.requires in unstored and u.key in self.sent:
                self.sent.remove(u.key)
                self.orphans.append(u.key)
                self.content = [f for f in self.content if f not in u.all()]
                self.markers = [f for f in self.markers if f not in u.all()]

    def upload_content(self):
        self._copy(self.root, self.remote, self.content)

    def publish_markers(self):
        """Check the payload winner before publishing its marker, then recheck the stored pair. Each payload is read
        back at most once: one this push uploaded is hashed here before its marker goes up, one already stored was
        hashed by verify_columns (`hashed`), and the store never replaces an object (--ignore-existing), so the
        recheck reads markers only."""
        root, remote, work = self.root, self.remote, self.work
        pairs = [self.units[key] for key in self.sent if key in self.column_markers]
        if not pairs:
            self._copy(root, remote, self.markers)
            return
        work.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='pairs-', dir=work) as folder:
            check = Path(folder)
            unread = [u.files[0] for u in pairs if u.key not in self.hashed]
            self._copy(remote, check / 'payload', unread)
            ready = self._ready_pairs(pairs, check)
            paired = {u.markers[0] for u in ready}
            self._copy(check / 'markers', remote, [m for m in self.markers if m in paired])
            self._copy(root, remote, [m for m in self.markers if m not in paired])
            if ready:
                self._confirm_pairs(ready, check)

    def _ready_pairs(self, pairs, check):
        """The pairs whose stored payload is ours, with their markers written under check/markers."""
        ready = []
        for u in pairs:
            payload, side = u.files[0], u.markers[0]
            digest = self.column_markers[u.key].strip()
            if u.key not in self.hashed and payload_digest(check / 'payload' / payload) != digest:
                self.refuse(u.key, 'another column payload was stored first')
                self.sent.remove(u.key)
                if side in self.markers:
                    self.markers.remove(side)
                continue
            ready.append(u)
            if side in self.markers:
                path = check / 'markers' / side
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(self.column_markers[u.key])
        return ready

    def _confirm_pairs(self, ready, check):
        now, dups = cache_transfer.remote_listing(self.remote)
        confirms = {
            u.key
            for u in ready
            if all(f in now and f not in dups for f in u.all())
            and now[u.files[0]] == (self.root / u.files[0]).stat().st_size
        }
        stored = [u.markers[0] for u in ready if u.key in confirms]
        self._copy(self.remote, check / 'confirm', stored)
        for u in ready:
            marker = marker_bytes(check / 'confirm' / u.markers[0]) if u.key in confirms else None
            if marker is None or marker.strip() != self.column_markers[u.key].strip():
                self.refuse(u.key, 'stored column pair differs after publication')
                self.sent.remove(u.key)

    def row(self, skipped):
        sent = len(set(self.sent))
        files = self.content + self.markers
        codes = {c['code'] for c in self.conflicts} | ({'E_CACHE_ORPHAN'} if self.orphans else set())
        return dict(
            event='push',
            root=str(self.root),
            remote=redact_connections(self.remote, remote=True),
            units=len(self.units),
            units_sent=sent,
            files_sent=len(files) + len(self.tar_bytes),
            bytes_sent=sum(self.tar_bytes.values()) + sum((self.root / f).stat().st_size for f in files),
            seconds=round(self.seconds, 2),
            already_stored=len(self.units) - sent - len(self.orphans) - len(self.conflicts),
            conflicts=self.conflicts,
            orphans=self.orphans,
            codes=sorted(codes),
            skipped=len(skipped),
            skipped_reasons=sorted({why.split(':')[0] for _, why in skipped}),
        )


def push(root, remote=None, work=None):
    """Upload the complete units of root that the store lacks: endpoints as one tar each, then single files, then
    markers. Never overwrites; a stored unit that differs from the local one is reported, not combined."""
    root = Path(root).resolve()
    remote = store_remote(remote)
    work = Path(work) if work else paths.work_root() / 'tmp'
    units, skipped = scan(root)
    job = _Push(root, remote, work, units, *cache_transfer.remote_listing(remote))
    job.plan()
    job.verify_columns()
    job.upload_tars()
    job.hold_back_dependents()
    job.upload_content()
    job.publish_markers()
    row = job.row(skipped)
    say(**row)
    return row
