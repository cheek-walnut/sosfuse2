"""Leases on the shared endpoint cache: which processes use a geometry folder, and when it may be removed.

A process registers a marker under the folder's users/ while it holds the geometry. The last user removes the folder
unless it was asked to keep it. One lock in the cache root covers folder creation, markers and removal.
"""

import contextlib
import fcntl
import os
import re
import shutil


@contextlib.contextmanager
def lease_lock(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.v3-leases.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except (ValueError, OverflowError):
        return False


def register_geometry(s, scope, root, layers=1):
    from sosfuse2.solve.ray_geometry_cpu import host_geometry

    # A stable parent lock protects constructor mkdir, marker registration and deletion.
    with lease_lock(root):
        g = host_geometry(s, scope, root, layers)
        users = g.cache / 'users'
        users.mkdir(exist_ok=True)
        (users / str(os.getpid())).write_text('v3\n')
    return g


def release_geometry(root, cache, success, keep=False):
    with lease_lock(root):
        # Only the exact registered endpoint directory may be removed.
        if (
            cache.parent.resolve() != root.resolve()
            or not re.fullmatch('endpoints_[0-9a-f]{20}', cache.name)
            or cache.is_symlink()
        ):
            raise RuntimeError('E_CACHE_TARGET: refusing unowned cache path')
        if not cache.exists():
            return dict(geometry_cache_removed=False, reason='already_absent')
        users = cache / 'users'
        (users / str(os.getpid())).unlink(missing_ok=True)
        live = []
        for marker in users.iterdir():
            if marker.name.isdecimal() and alive(marker.name):
                live.append(marker.name)
            elif marker.name.isdecimal():
                marker.unlink()
            else:
                live.append(marker.name)  # unknown marker: fail closed
        reason = 'failed_attempt' if not success else 'keep_geometry' if keep else 'active_users' if live else 'removed'
        if reason == 'removed':
            try:
                shutil.rmtree(cache)
            except OSError:
                return dict(geometry_cache_removed=False, reason='E_CACHE_REMOVE_FAILED')
        return dict(geometry_cache_removed=reason == 'removed', reason=reason)
