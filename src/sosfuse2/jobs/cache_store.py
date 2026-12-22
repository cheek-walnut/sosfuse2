"""Shared bake cache store: one copy per content key.

Store  : <rclone remote>:<path>/{geometry,attach,columns}/<the key names the pipeline already uses>; the remote is named by
         SKY_CACHE_REMOTE or the remote= argument, never built in (the remote work folder is the original, local copies are caches).
Mirror : SKY_CACHE_MIRROR (default <work root>/sky-cache)/{geometry,attach,columns}; callers may pass it as --geometry-cache,
         --column-cache and STRATO_ATTACH_CACHE (cold runs such as reference_checks.py --gf keep their own empty caches).

  python -B -m sosfuse2.jobs.cache_store list [--json]
  python -B -m sosfuse2.jobs.cache_store push <local_root>                 complete units only, never overwrites
  python -B -m sosfuse2.jobs.cache_store pull (--all | --keys K ...) [--legacy] <local_root>
  python -B -m sosfuse2.jobs.cache_store pack-for-remote [--local DIR] (--all | K ...) <out.tar>

A unit is what is checked complete, transferred and never overwritten. Local layout = the pipeline's (paths relative
to the root); columns use checksum markers to detect incomplete transfers:
  geometry/endpoints_<20 hex>   local: identity.json, source_height.json, packed/complete.json,
      packed/journal.jsonl, packed/layout.json and every packed/<field>.bin of the size layout.json names
      (solve/ray_geometry.py). Other files such as users/, *.lock,
      *.tmp never belong to it. Store: geometry/endpoints_<sig>.tar, MANIFEST.json first ([rel, bytes, sha256] per
      file + content_sha256), deterministic members. The signature leaves the scale height out
      (precompute/endpoint_identity.py) while end_col[:,1] and source_height.json come from the height that built it, so two
      valid local copies of one key can differ: a store tar with missing or different required members is
      E_CACHE_CONFLICT (kept, never overwritten or combined). Pull streams the tar, checks every member against the
      manifest and publishes the folder under the builder lock.
  geometry/endpoints_<sig>/aerosol/<name>.f4  per-height column with a .f4.sha256 marker; needs its endpoints.
  geometry/endpoints_<sig>/host_cache/<64 hex>.hcache  one-file envelope (host_cache.py): header size check.
  geometry/host_sun/.../sun_columns.npz      sun table (tmp + os.replace, sun_parallel.py): zip directory check.
  attach/attach_geometry_<24 hex>.npz        published by atomic rename only (precompute/attach_cache.py,
      stratosphere.py): zip directory check. attach/attach_<16 hex>.done (group markers, a dedup hint:
      precompute/attach_cache.py) travel after every npz.
  columns/<64 hex>   <key>.npy + marker <key>.sha256 = sha256(npy) (column_cache.py). The marker is attached only
      to an npy this push uploaded or a stored npy whose bytes were downloaded and hashed equal; a stored marker that
      differs is E_CACHE_CONFLICT.
  Single-file units already stored with another size are E_CACHE_CONFLICT (same size: kept, contents not compared).
Legacy: earlier stores used loose endpoint files
(geometry/endpoints_<sig>/{identity.json,source_height.json,packed/*}). That form is never written again and is read
only by `pull --legacy` when no tar of the signature exists; `list` marks it. Nothing is deleted.
Pull downloads into <root>/.cache_store/pull-* (same file system), re-checks every unit there, then publishes with the
pipeline's own locks or no-clobber hard links. It never replaces a file the mirror already has.
Column pairs publish the checksum marker first under the per-key lock. An interruption before the payload
leaves the marker in place and a retry reports E_CACHE_LOCAL_PARTIAL.
Concurrency: endpoints folders are leased under .v3-leases.lock and built under <sig>.lock
(jobs/geometry_lease.py and solve/ray_geometry_cpu.py), and complete.json is written last (solve/ray_geometry.py). A caller sharing geometry must retain it;
aerosol columns, host sidecars and sun tables take per-file locks and publish by
os.replace (solve/aerosol_column_store.py, host_cache.py); attach files are computed in a private overlay and
renamed in (precompute/attach_cache.py); columns are read and written under a per-key lock (column_cache.py),
first-use markers stay in each job's work root; the geometry-only prefetch attaches through the same overlay.
flock needs a local file system (keep the mirror on a local disk).
Failures: CacheStoreError or row codes with stable E_CACHE_* names; rclone output is cut to its tail with URLs and
token-like values removed."""

import argparse
import errno
import json
import os
import shutil
import sys
import tarfile
import tempfile
import uuid
from pathlib import Path
from typing import Any

from sosfuse2.foundation import paths
from sosfuse2.jobs import cache_transfer
from sosfuse2.jobs.cache_pull import pull
from sosfuse2.jobs.cache_push import push
from sosfuse2.jobs.cache_transfer import clean, say
from sosfuse2.jobs.cache_units import LEGACY, group_remote, ordered, select, sha_file

# Also read through this module by callers of push() and pull(). REMOTE is a copy: set SKY_CACHE_REMOTE or pass remote=.
from sosfuse2.jobs.cache_transfer import REMOTE as REMOTE
from sosfuse2.jobs.cache_units import CacheStoreError as CacheStoreError, scan as scan

# The mirror is the operator's: None -> <work root>/sky-cache (mirror()).
MIRROR = os.environ.get('SKY_CACHE_MIRROR') or None


def mirror():
    return Path(MIRROR) if MIRROR else paths.work_root() / 'sky-cache'


def _anonymous(info):
    info.uid = info.gid = 0
    info.uname = info.gname = ''  # no local account names in archives for remote machines
    return info


def pack_for_remote(keys, out, local=None, remote=None):
    """Cache input archive for a bake (extract_to: work): a plain tar of cache/<unit files> (the local layout). It is
    built from the local mirror when one is given; otherwise the selected units are first pulled into a temporary mirror
    next to out. A failure leaves neither the temporary mirror nor a partial tar, so the same command can simply be run
    again."""
    out = Path(out).resolve()
    tmp_mirror = None
    part = None
    try:
        if local is None:
            try:
                out.parent.mkdir(parents=True, exist_ok=True)
                tmp_mirror = Path(tempfile.mkdtemp(dir=out.parent, prefix=f'.{out.name}.mirror-'))
            except OSError as exc:
                raise CacheStoreError('E_CACHE_LOCAL_ROOT', f'{out.name}: {type(exc).__name__}') from None
            row: dict[str, Any] = pull(tmp_mirror, keys, remote)
            if row['codes']:
                raise CacheStoreError(row['codes'][0], 'pull for the remote archive failed: ' + json.dumps(row['failed']))
            local = tmp_mirror
        units, _ = scan(Path(local))
        chosen = select(units, keys)
        for u in chosen.values():
            if u.requires and u.requires not in chosen:
                raise CacheStoreError('E_CACHE_ORPHAN', u.key + ' without ' + u.requires)
        try:
            candidate = out.with_name(f'.{out.name}.{uuid.uuid4().hex}.part')
            with candidate.open('xb') as handle:
                part = candidate
                with tarfile.open(fileobj=handle, mode='w', format=tarfile.PAX_FORMAT) as t:
                    for u in ordered(chosen):
                        for f in u.all():
                            t.add(Path(local) / f, arcname='cache/' + f, recursive=False, filter=_anonymous)
            size = part.stat().st_size
            digest = sha_file(part)
            os.replace(part, out)
        except OSError as exc:
            raise CacheStoreError(
                'E_CACHE_DISK_FULL' if exc.errno == errno.ENOSPC else 'E_CACHE_LOCAL_IO', type(exc).__name__
            ) from None
    finally:
        if part is not None:
            part.unlink(missing_ok=True)
        if tmp_mirror is not None:
            shutil.rmtree(tmp_mirror, ignore_errors=True)
    row = dict(
        event='pack_for_remote',
        out=str(out),
        units=len(chosen),
        files=sum(len(u.all()) for u in chosen.values()),
        bytes=size,
        sha256=digest,
        keys=sorted(chosen),
    )
    say(**{k: v for k, v in row.items() if k != 'keys'})
    return row


def list_store(remote=None) -> dict[str, Any]:
    have, dups = cache_transfer.remote_listing(remote)
    units = group_remote(have, dups)
    rows = [u.row() for u in ordered(units)]
    used = {f for u in units.values() for f in u.all()}
    tar_keys = {u.key for u in units.values() if u.fmt == 'tar'}
    legacy_shadowed = sorted(f for f in have if (m := LEGACY.fullmatch(f)) and m.group(1) in tar_keys)
    loose = sorted(set(have) - used - set(legacy_shadowed))
    return dict(
        units=rows,
        bytes=sum(have.values()),
        files=len(have),
        duplicates=sorted(dups),
        legacy_superseded=legacy_shadowed,
        incomplete_or_unknown=loose,
    )


def parser():
    p = argparse.ArgumentParser(prog='python -m sosfuse2 cache_store', description=__doc__ and __doc__.split('\n\n')[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('list', help='units held by the store')
    s.add_argument('--json', action='store_true', help='print the whole listing as JSON instead of one line per unit')
    s = sub.add_parser('push', help='upload the complete units of a local root that the store lacks')
    s.add_argument('local_root', type=Path, help='folder holding geometry/, attach/ and columns/')
    s.add_argument('--report', type=Path, help='also write the result as JSON to this file')
    s = sub.add_parser('pull', help='download units that a local root lacks')
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument('--all', action='store_true', help='every unit of the store')
    g.add_argument('--keys', nargs='+', help='unit keys as `list` prints them')
    s.add_argument('--legacy', action='store_true', help='also read loose endpoints folders of the first fill')
    s.add_argument('local_root', type=Path, nargs='?', help='folder that receives geometry/, attach/ and columns/')
    s.add_argument('--report', type=Path, help='also write the result as JSON to this file')
    s = sub.add_parser('pack-for-remote', help='one tar of cache/<unit files> for a run on another machine')
    s.add_argument(
        '--local', type=Path, help='local root to pack from (default: pull the units into a temporary folder first)'
    )
    s.add_argument('--all', action='store_true', help='every unit, instead of keys')
    s.add_argument('items', nargs='+', help='keys..., then out.tar')
    return p


def main(argv=None):
    p = parser()
    a = p.parse_args(argv)
    if a.cmd == 'pull' and a.local_root is None:  # `pull --keys K ... <local_root>`: --keys took the root too
        if not a.keys or len(a.keys) < 2:
            p.error('pull needs <local_root>')
        a.local_root = Path(a.keys.pop())
    try:
        if a.cmd == 'list':
            row = list_store()
            if a.json:
                print(json.dumps(row, indent=1))
            else:
                for r in row['units']:
                    print(f"{r['bytes']:>12d}  {r['files']:>3d}  {r['kind']:<17s} {r['key']}")
                print(
                    f"total {row['bytes']} bytes, {row['files']} files, {len(row['units'])} units, {len(row['incomplete_or_unknown'])} loose, "
                    f"{len(row['legacy_superseded'])} superseded legacy, {len(row['duplicates'])} duplicated"
                )
            return 1 if row['duplicates'] else 0
        if a.cmd == 'push':
            row = push(a.local_root)
        elif a.cmd == 'pull':
            row = pull(a.local_root, None if a.all else a.keys, legacy=a.legacy)
        else:
            *keys, out = a.items
            if not a.all and not keys:
                raise CacheStoreError('E_CACHE_ARGS', 'pack-for-remote needs keys or --all')
            if a.all and keys:  # --all would otherwise pack every unit and ignore the keys without a word
                raise CacheStoreError('E_CACHE_ARGS', 'pack-for-remote takes keys or --all, not both')
            row = pack_for_remote(None if a.all else keys, out, a.local)
        if getattr(a, 'report', None):
            a.report.parent.mkdir(parents=True, exist_ok=True)
            a.report.write_text(json.dumps(row, indent=1) + '\n')
        return 1 if row.get('codes') else 0
    except CacheStoreError as exc:
        code, detail = exc.code, clean(exc.detail)
    except Exception as exc:  # noqa: BLE001 - Give unexpected CLI failures a stable code.
        code, detail = 'E_CACHE_INTERNAL', clean(f'{type(exc).__name__}: {exc}')
    say(event='error', cmd=a.cmd, code=code, detail=detail)
    print(f'{code}: {detail}', file=sys.stderr, flush=True)
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
