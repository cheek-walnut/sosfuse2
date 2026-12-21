"""Publish complete files beside their destinations.

Each replace is atomic for readers on the same filesystem. Callers own
locking, ordering between products, and the record of a completed run.
"""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import secrets
import stat


@contextmanager
def atomic_output(path, *, mode=0o666):
    """Replace path after the stream closes successfully. The umask applies to mode."""

    def create(name, flags):
        return os.open(name, flags, mode)

    path = Path(path)
    # A fixed-length component also works when the destination is at NAME_MAX.
    temporary = path.with_name(f'.{secrets.token_hex(12)}.tmp')
    # Exclusive creation keeps us from overwriting or cleaning up another writer's file.
    stream = open(temporary, 'xb', opener=create)
    try:
        with stream:
            yield stream
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def write_text(path, text):
    """Replace a UTF-8 document, keeping the permissions of an existing regular file."""
    path = Path(path)
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        mode = None
    with atomic_output(path) as stream:
        if mode is not None and stat.S_ISREG(mode):
            os.fchmod(stream.fileno(), mode & 0o777)
        stream.write(text.encode('utf-8'))


def write_json(path, data, *, indent=2):
    """Publish a UTF-8 JSON document with a trailing newline and finite numbers."""
    write_text(path, json.dumps(data, indent=indent, allow_nan=False) + '\n')
