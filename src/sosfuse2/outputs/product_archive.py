"""Stream and verify the products published by pack_state.

Member names and first-order metadata are shared with the writer. Verification
runs under the caller's output lock. The only optional write is to a caller-owned
scratch stream for a missing first-order table.
"""

import contextlib
import hashlib
import json
import shutil
import subprocess
import tarfile
import tempfile

TABLE = 'table.npz'
FIRST_ORDER = 'first_order.npz'
_PRODUCTS = (TABLE, 'meta.json', 'preview_m03.png', 'preview_m06.png')


class FirstOrderConflict(RuntimeError):
    """The loose and archived first-order files have different digests."""


def member_names(exported):
    """Required regular files in the order the packer writes them."""
    return _PRODUCTS + (FIRST_ORDER,) if exported else _PRODUCTS


def first_order_recorded(meta):
    first = meta.get('first_order')
    return isinstance(first, dict) and first.get('file') == FIRST_ORDER


def _drain(stream):
    while stream.read(1024 * 1024):
        pass


def _finish_decoder(process, stderr, tar_error=None):
    # tarfile can stop before the record padding. Read to EOF before waiting
    # so zstd can finish even with a small pipe buffer.
    _drain(process.stdout)
    status = process.wait()
    if status:
        stderr.seek(0)
        detail = stderr.read().decode(errors='replace').strip()[-300:]
        message = f'E_PACK_VERIFY: zstd decode failed (exit {status}{": " + detail if detail else ""})'
        if tar_error is not None:
            message += f'; {type(tar_error).__name__}: {tar_error}'
        raise RuntimeError(message) from tar_error


@contextlib.contextmanager
def _decoded_pack(path):
    command = ['zstd', '-q', '-dc', str(path)]
    with tempfile.TemporaryFile() as err, subprocess.Popen(command, stdout=subprocess.PIPE, stderr=err) as process:
        try:
            with tarfile.open(fileobj=process.stdout, mode='r|') as archive:
                yield archive
        except (tarfile.TarError, EOFError) as exc:
            # A failed decoder can leave a partial tar header or member.
            _finish_decoder(process, err, exc)
            raise
        _finish_decoder(process, err)


def _same_table(stream, loose_table):
    """A replay can have different NPZ bytes. Its axes must match exactly."""
    import numpy as np

    from .radiance_table import read_table

    with tempfile.TemporaryFile() as archived, loose_table.open('rb') as loose:
        shutil.copyfileobj(stream, archived)
        archived.seek(0)
        if hashlib.file_digest(archived, 'sha256').digest() == hashlib.file_digest(loose, 'sha256').digest():
            return True
        archived.seek(0)
        loose.seek(0)
        axes, radiance = read_table(archived)
        expected_axes, expected = read_table(loose)
    for axis, reference in zip(axes, expected_axes, strict=True):
        if axis.dtype != reference.dtype or not np.array_equal(axis, reference):
            return False
    return np.allclose(radiance, expected, rtol=1e-5, atol=0)


def _verify_manifest(names, meta, signature, export_first_order):
    from ..atmosphere.spectral import KNOWN_FORMATS, normalize_meta
    from .radiance_table import exports_first_order

    exported = isinstance(meta, dict) and exports_first_order(meta)
    if export_first_order is not None and export_first_order != exported:
        raise RuntimeError('E_PACK_VERIFY: first-order setting differs')
    if exported and not first_order_recorded(meta):
        raise RuntimeError('E_PACK_VERIFY: first-order metadata missing')
    # A set comparison would silently accept duplicate members.
    if (
        sorted(names) != sorted(member_names(exported))
        or not isinstance(meta, dict)
        or meta.get('complete') is not True
        or meta.get('signature') != signature
    ):
        raise RuntimeError('E_PACK_VERIFY: members or identity')
    record_format = normalize_meta(meta).get('record_format')
    if record_format not in KNOWN_FORMATS:
        raise RuntimeError(f'E_PACK_VERIFY: unsupported table format {record_format!r}')


def verify_pack(
    path,
    signature,
    *,
    export_first_order=None,
    first_order_sha=None,
    table_sha=None,
    loose_table=None,
    restore_first=None,
):
    """Read the entire zstd stream, checking the manifest and any supplied comparisons.

    A fresh publication uses exact digests. A previously packed result can
    instead be compared to a loose replay and supply a first-order scratch file.
    The caller publishes that file only after all checks succeed.
    """
    names = []
    meta = None
    with _decoded_pack(path) as archive:
        for member in archive:
            if not member.isfile():
                raise RuntimeError('E_PACK_VERIFY: unexpected member')
            names.append(member.name)
            with archive.extractfile(member) as stream:
                if member.name == 'meta.json':
                    meta = json.load(stream)
                elif member.name == TABLE and table_sha is not None:
                    if hashlib.file_digest(stream, 'sha256').hexdigest() != table_sha:
                        raise RuntimeError('E_PACK_VERIFY: archived radiance table differs')
                elif member.name == TABLE and loose_table is not None:
                    if not _same_table(stream, loose_table):
                        raise RuntimeError('E_PACK_VERIFY: archived radiance table differs')
                elif member.name == FIRST_ORDER and restore_first is not None:
                    shutil.copyfileobj(stream, restore_first)
                elif member.name == FIRST_ORDER and first_order_sha is not None:
                    if hashlib.file_digest(stream, 'sha256').hexdigest() != first_order_sha:
                        raise FirstOrderConflict('E_PACK_VERIFY: first-order table differs')
                else:
                    _drain(stream)
        _verify_manifest(names, meta, signature, export_first_order)
