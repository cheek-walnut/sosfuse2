"""Transfers between the shared store and local folders through rclone.

No built-in store: the remote and the rclone config are the operator's. REMOTE None is E_CACHE_REMOTE_MISSING when a
store operation needs it; CONFIG None is rclone's own default config file. Output of rclone is cut to its tail with
URLs and token-like values removed.
"""

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from threading import Event, Timer

from .cache_archive import extract_tar, read_manifest
from .cache_units import KINDS, CacheStoreError

REMOTE = os.environ.get('SKY_CACHE_REMOTE') or None
CONFIG = os.environ.get('SKY_CACHE_RCLONE_CONFIG') or None
HEAD = 1 << 20  # bytes read to get a stored tar's manifest (first member)


def store_remote(remote):
    """The rclone path of the store: the argument, else SKY_CACHE_REMOTE."""
    r = remote or REMOTE
    if not r:
        raise CacheStoreError('E_CACHE_REMOTE_MISSING', 'no cache store remote: pass remote= or set SKY_CACHE_REMOTE')
    return r


def say(**kw):
    """One result line of a cache-store command."""
    print('CACHE_STORE ' + json.dumps(kw, default=str), flush=True)


def redact_connections(text, *, remote=False):
    """Hide all rclone connection parameters, retaining the backend and remote path."""
    text = str(text)
    start = re.compile(r'(?<![\w.+@-])(:?[\w.+@-]+(?: [\w.+@-]+)*),(?=[\w.-]+(?:=|,|:))')
    parts = []
    pos = 0
    while match := (start.match(text, pos) if remote else start.search(text, pos)):
        outer = text[match.start() - 1] if match.start() and text[match.start() - 1] in "'\"" else None
        parts.extend((text[pos : match.end()], '<redacted>'))
        i = match.end()
        quote = None
        while i < len(text):
            c = text[i]
            if quote:
                if c == quote:
                    if i + 1 < len(text) and text[i + 1] == quote:
                        i += 1
                    else:
                        quote = None
            elif c in "'\"":
                quote = c
            elif c == ':' and text[i + 1 : i + 3] != '//':
                break
            i += 1
        if remote:
            parts.append(text[i:])
            return ''.join(parts)
        end = i + 1 if i < len(text) else i
        if outer:
            while end < len(text) and text[end] != outer:
                end += 1
        else:
            while end < len(text) and not text[end].isspace() and text[end] not in "'\"":
                end += 1
        parts.append(text[i:end])
        pos = end
    parts.append(text[pos:])
    return ''.join(parts)


def clean(text, limit=600):
    """rclone output for a record: tail only, URLs and token-like values removed (signed URLs and OAuth tokens are
    secrets until they expire)."""
    text = redact_connections(text)
    text = re.sub(r'(?i)\b[a-z][a-z0-9+.-]*://\S+', '<url>', text)
    text = re.sub(r'(?i)\b(bearer|basic)\s+\S+', r'\1 <redacted>', text)
    text = re.sub(r'\bya29\.[\w.-]+', '<redacted>', text)  # Google OAuth access token
    text = re.sub(
        r'(?i)(?<![\w.-])([a-z0-9_.-]*secret[a-z0-9_.-]*|[a-z0-9_.-]*_key(?:_id)?|'
        r'access_token|refresh_token|token|bearer|authorization|signature|x-amz-[a-z-]+|key|password)'
        r'''(["']?\s*[:=]\s*|\s+)(?:"(?:\\.|""|[^"\\\n])*(?:"|(?=\n|$))|'''
        r"""'(?:\\.|''|[^'\\\n])*(?:'|(?=\n|$))|[^\s"',}\]]+)""",
        r'\1=<redacted>',
        text,
    )
    return text[-limit:]


def rclone_exe():
    exe = os.environ.get('SKY_CACHE_RCLONE') or shutil.which('rclone')
    if not exe:
        try:
            exe = str(Path('~/.local/bin/rclone').expanduser())
        except RuntimeError:  # no home directory (container user without a passwd entry): no default location
            raise CacheStoreError('E_CACHE_RCLONE_MISSING', 'rclone not found (no home directory)') from None
    if not (Path(exe).is_file() and os.access(exe, os.X_OK)):
        raise CacheStoreError('E_CACHE_RCLONE_MISSING', 'rclone not found')
    return exe


def rclone_cmd(args):
    if CONFIG is None:
        return [rclone_exe(), *args]  # rclone's default config file
    if not Path(CONFIG).is_file():
        raise CacheStoreError('E_CACHE_CONFIG_MISSING', 'rclone config not found')
    return [rclone_exe(), '--config', CONFIG, *args]


def rclone(args, ok=(0,), timeout=7200, binary=False):
    cmd = rclone_cmd(args)
    try:
        r = subprocess.run(cmd, capture_output=True, text=not binary, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise CacheStoreError('E_CACHE_RCLONE_TIMEOUT', f'{args[0]} after {timeout} s') from None
    except OSError as exc:
        raise CacheStoreError('E_CACHE_RCLONE_MISSING', type(exc).__name__) from None
    if r.returncode not in ok:
        err = r.stderr.decode(errors='replace') if binary else (r.stderr or r.stdout)
        raise CacheStoreError('E_CACHE_RCLONE', f'{args[0]} rc={r.returncode} {clean(err)}')
    return r


def remote_listing(remote=None):
    """({rel path: bytes}, {rel paths listed more than once}); a store folder that does not exist yet is empty."""
    remote = store_remote(remote)
    r = rclone(['lsjson', '-R', '--files-only', remote], ok=(0, 3))
    if r.returncode == 3:
        if 'directory not found' in (r.stderr + r.stdout):
            return {}, set()
        raise CacheStoreError('E_CACHE_RCLONE', f'lsjson rc=3 {clean(r.stderr or r.stdout)}')
    try:
        rows = json.loads(r.stdout or '[]')
    except ValueError:
        raise CacheStoreError('E_CACHE_LIST_FORMAT', 'lsjson output is not JSON') from None
    files, dups = {}, set()
    for row in rows:
        if row['Path'].split('/', 1)[0] not in KINDS:
            continue
        if row['Path'] in files:
            dups.add(row['Path'])
        files[row['Path']] = int(row['Size'])
    return files, dups


def remote_files(remote=None):
    return remote_listing(remote)[0]


def remote_manifest(remote, key):
    m = read_manifest(rclone(['cat', '--head', str(HEAD), f'{remote}/{key}.tar'], binary=True).stdout)
    if m.get('key') != key:
        raise CacheStoreError('E_CACHE_MANIFEST', 'manifest of another key')
    return m


def copy_files(src, dst, rels, work):
    """rclone copy of exactly these relative paths (unit files only: never a lock, tmp or lease marker); never
    replaces a destination file (--ignore-existing). rclone refuses other filter flags next to --files-from-raw."""
    if not rels:
        return 0.0
    bad = [r for r in rels if r.endswith(('.lock', '.tmp')) or '/users/' in r]
    if bad:
        raise CacheStoreError('E_CACHE_FILTER', f'{len(bad)} lock/tmp/lease paths in a transfer list')
    work.mkdir(parents=True, exist_ok=True)
    listing = work / f'files-{uuid.uuid4().hex[:8]}.txt'
    listing.write_text(''.join(r + '\n' for r in rels))
    t0 = time.monotonic()
    try:
        rclone(
            ['copy', '--files-from-raw', str(listing), '--ignore-existing', '--no-traverse', '-q', str(src), str(dst)]
        )
    finally:
        listing.unlink(missing_ok=True)
    return time.monotonic() - t0


def stream_tar(remote, key, dst):
    """`rclone cat <key>.tar` piped into extract_tar (no temporary tar). Returns the manifest."""
    with tempfile.TemporaryFile() as err:
        p = subprocess.Popen(rclone_cmd(['cat', f'{remote}/{key}.tar']), stdout=subprocess.PIPE, stderr=err)
        expired = Event()

        def expire():
            if p.poll() is None:
                p.kill()
                expired.set()

        timer = Timer(7200, expire)
        timer.start()
        failure = None
        try:
            m = extract_tar(p.stdout, key, dst)
            p.stdout.read()  # drain (tar end blocks)
        except Exception as e:  # noqa: BLE001 - Preserve extraction failures until the download status is known.
            failure = e
        finally:
            try:
                p.stdout.close()
                rc = p.wait()
            finally:
                timer.cancel()
                timer.join()
                if p.poll() is None:
                    p.kill()
                    p.wait()
        if expired.is_set():
            raise CacheStoreError('E_CACHE_RCLONE_TIMEOUT', 'cat after 7200 s') from failure
        # A write that failed here (disk full) stopped rclone by closing its pipe, so the local error is the reason.
        if isinstance(failure, OSError) and failure.errno is not None:
            raise failure
        # A failed download is reported as such, even when it made the tar unreadable (rclone reason kept).
        if rc:
            err.seek(0)
            raise CacheStoreError(
                'E_CACHE_RCLONE', f'cat rc={rc} {clean(err.read().decode(errors="replace"))}'
            ) from failure
        if failure is not None:
            raise failure
    return m
