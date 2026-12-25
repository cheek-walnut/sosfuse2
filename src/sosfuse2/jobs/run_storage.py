"""On-disk run outputs, source reuse and archive verification."""

import contextlib
import errno
import fcntl
import json
import math

from ..atmosphere.components import check_current, check_optics
from ..foundation.atomic_io import atomic_output, write_json
from ..foundation.content_identity import raw_sha
from ..outputs.product_archive import FIRST_ORDER, TABLE
from ..outputs.product_archive import FirstOrderConflict as FirstOrderConflict
from ..outputs.product_archive import verify_pack as verify_pack


def _has_nonfinite_nested(value):
    if isinstance(value, float):
        return not math.isfinite(value)
    if isinstance(value, list):
        return any(_has_nonfinite_nested(item) for item in value)
    return False


def _null_nonfinite_nested(value):
    if isinstance(value, float):
        return None if not math.isfinite(value) else value
    if isinstance(value, list):
        return [_null_nonfinite_nested(item) for item in value]
    return value


def _copy_for_json(data):
    """Replace non-finite diagnostic entries only in source_solve.history[].record_observer_relative on a copy."""
    if not isinstance(data, dict) or 'source_solve' not in data:
        return data
    solve = data['source_solve']
    records = [solve] if isinstance(solve, dict) else solve if isinstance(solve, list) else None
    if records is None:
        return data
    needs_copy = any(
        isinstance(rec, dict)
        and isinstance(rec.get('history'), list)
        and any(
            isinstance(row, dict) and _has_nonfinite_nested(row.get('record_observer_relative'))
            for row in rec['history']
        )
        for rec in records
    )
    if not needs_copy:
        return data
    copied = dict(data)

    def clean_record(rec):
        if not isinstance(rec, dict) or not isinstance(rec.get('history'), list):
            return rec
        history = [
            dict(row, record_observer_relative=_null_nonfinite_nested(row['record_observer_relative']))
            if isinstance(row, dict) and 'record_observer_relative' in row
            else row
            for row in rec['history']
        ]
        return dict(rec, history=history)

    copied['source_solve'] = clean_record(solve) if isinstance(solve, dict) else [clean_record(r) for r in records]
    return copied


def atomic_json(path, data):
    write_json(path, _copy_for_json(data))


def update_metadata(path, changes):
    """Extend the latest record, including the peak RSS and elapsed time updated by the packer."""
    meta = json.loads(path.read_text())
    meta.update(changes)
    atomic_json(path, meta)


def output_identity_message(path, reason):
    return (
        f'E_OUTPUT_IDENTITY: {path}: {reason}. '
        'If this output is from an earlier code version, rerun with a new --work-root or --out-name. To reuse the name, '
        'first move the old entries of out/, tmp/ and pack/ together: a rerun replaces all three.'
    )


def enable_spectral_previews(module):
    """Compatibility no-op: outputs.pack_state.previews handles all wavelength counts."""
    return None


@contextlib.contextmanager
def output_lock(out):
    """Hold the output's exclusive worker lock through all writes and verification."""
    with (out / '.worker.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('E_OUTPUT_BUSY: out_name already owned by another worker')
        yield


@contextlib.contextmanager
def source_lock(src_out):
    """Pin the source arrays, metadata and anchor table together for one derived run."""
    path = src_out / '.worker.lock'
    try:
        lock = path.open('a+')  # NFSv4 grants a shared lock only on a file open for reading
    except FileNotFoundError:
        raise RuntimeError('E_EXTRA_SOURCE: source job meta missing')
    except OSError as exc:
        if exc.errno not in (errno.EACCES, errno.EPERM, errno.EROFS):
            raise
        try:
            lock = path.open('r')
        except FileNotFoundError:
            # Read-only source folder with no existing worker lock.
            yield
            return
    with lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('E_EXTRA_SOURCE: source job is owned by a running worker (.worker.lock)')
        yield


def check_output(out, signature, optics):
    """Allow an interrupted or completed output with the same optical state and signature."""
    meta_path = out / 'meta.json'
    if meta_path.exists():
        from ..atmosphere.spectral import normalize_meta

        previous = normalize_meta(json.loads(meta_path.read_text()))
        check_optics(previous.get('optics_state'), optics)
        if previous.get('signature') != signature:
            raise RuntimeError(
                output_identity_message(out, f"signature differs (stored format={previous.get('record_format')!r})")
            )


def read_source_metadata(src_out, src, optics, expected):
    """Verify the source job before solver construction, under its shared lock."""
    try:
        meta = json.loads((src_out / 'meta.json').read_text())
    except (OSError, ValueError):
        raise RuntimeError('E_EXTRA_SOURCE: source job meta missing')
    if not src.is_file():
        raise RuntimeError('E_EXTRA_SOURCE: source.npz missing')
    check_current(meta.get('physics'), what='source job')
    if meta.get('density') is None:
        raise RuntimeError('E_EXTRA_SOURCE: density profile missing')
    check_optics(meta.get('optics_state'), optics)
    bad = [key for key, value in expected.items() if meta.get(key) != value]
    if bad:
        raise RuntimeError('E_EXTRA_SOURCE: source meta differs: ' + ','.join(bad))
    return meta


def invalidate_completed(out):
    """Keep the signature while marking a rerun incomplete before replacing any arrays."""
    meta_path = out / 'meta.json'
    if meta_path.is_file():
        previous = json.loads(meta_path.read_text())
        if previous.get('complete'):
            atomic_json(meta_path, dict(previous, complete=False))


def write_source(prepare, fields, h, chi, wl, *, physical, optics, record):
    """Store CPU float32 source chunks (flattened height/zenith cell, expansion row, wavelength).
    The final axis contains physical wavelengths in nm, without padding. h (km), chi
    (radians) and wl are 1-D host coordinates, normally float64. Strided chunks are
    accepted and joined along wavelength. All inputs are read without in-place changes.
    """
    import numpy as np

    from ..solve.configuration import refraction_metadata

    record = dict(record, **refraction_metadata(record.get('settings', {})))
    with atomic_output(prepare / 'source.npz') as stream:
        np.savez(
            stream,
            source=np.concatenate(fields, axis=-1),
            h=h,
            chi=chi,
            wavelength_nm=wl,
            physics=np.array(json.dumps(physical, sort_keys=True)),
            optics_state=np.array(json.dumps(optics, sort_keys=True)),
            source_record=np.array(json.dumps(record, sort_keys=True, allow_nan=False)),
        )


def write_moments(prepare, moments, h, chi, wl, order):
    """Store CPU float32 moment chunks (cell, moment slot, wavelength), accepting strided views."""
    import numpy as np

    with atomic_output(prepare / 'moment.npz') as stream:
        np.savez(
            stream,
            moment=np.concatenate(moments, axis=-1),
            h=h,
            chi=chi,
            wavelength_nm=wl,
            L=np.int32(order),
            layout=np.array(
                '(cell=ih*n_chi+ic, slot, channel); slot [0:4] Rayleigh coherency, [4:4+K] scalar radiance SH k=l(l+1)/2+m (m>=0, cos m phi), frame up=radial ex=sun-ward horizontal'
            ),
        )


def write_table(out, table, wl, hs, el, az, *, first_tables=None):
    """Write the README radiance table in W m^-2 sr^-1 nm^-1.

    Axes are solar elevation, view elevation, relative azimuth (all degrees), and
    wavelength (nm). The CPU float32 table normally has contiguous wavelength lanes.
    NumPy strides are accepted for every array. Coordinates are saved as float32.
    The writer reads the arrays without modifying them. Optional first-order chunks
    have the same axes and units and cover successive slices of the wavelength axis.
    """
    from ..outputs.radiance_table import save_first_order, save_table

    save_table(out / TABLE, table, wl, hs, el, az, compressed=False)
    return save_first_order(out, first_tables, wl, hs, el, az) if first_tables is not None else {}


def write_run_arrays(
    out, prepare, table, wl, hs, el, az, *, h, chi, fields, moments, order, physical, optics, record, first_tables=None
):
    """Publish one solve's host arrays under its output lock. See write_source and write_table for layouts."""
    invalidate_completed(out)
    write_source(prepare, fields, h, chi, wl, physical=physical, optics=optics, record=record)
    if moments:
        write_moments(prepare, moments, h, chi, wl, order)
    return write_table(out, table, wl, hs, el, az, first_tables=first_tables)


def pack_output(out, pack_dir, started, signature, *, verify, reuse_previews=False):
    """Publish and check the archive while the caller still owns the output."""
    from ..outputs import pack_state

    if reuse_previews:
        pack = pack_state.pack_state(out, pack_dir, 'zstd', started=started, reuse_previews=True)
    else:
        pack = pack_state.pack_state(out, pack_dir, 'zstd', started=started)
    from ..outputs.radiance_table import exports_first_order

    exported = exports_first_order(json.loads((out / 'meta.json').read_text()))
    verify(
        pack,
        signature,
        export_first_order=exported,
        table_sha=raw_sha(out / TABLE),
        first_order_sha=raw_sha(out / FIRST_ORDER) if exported else None,
    )
    return pack


def check_anchor_rows(src_out, table, hs):
    """Compare the two shared elevation rows while the source lock is held."""
    import numpy as np

    with np.load(src_out / TABLE) as f:
        ref = f['radiance']
        ref_hs = f['solar_elevation_deg']
    anchors = {}
    for h in (-3.0, -6.0):
        a_row = table[int(np.flatnonzero(hs == h)[0])]
        b_row = ref[int(np.flatnonzero(ref_hs == h)[0])]
        if not (np.isfinite(a_row).all() and np.isfinite(b_row).all()):
            raise RuntimeError('E_EXTRA_ANCHOR: non-finite anchor row')
        anchors[str(h)] = dict(max_rel=float(np.max(np.abs(a_row - b_row)) / max(float(np.max(np.abs(b_row))), 1e-30)))
    for row in anchors.values():
        row['within_tol'] = bool(np.isfinite(row['max_rel']) and row['max_rel'] <= 1e-5)
    if not all(v['within_tol'] for v in anchors.values()):
        raise RuntimeError('E_EXTRA_ANCHOR: anchor rows differ from source table by >1e-5')
    return anchors
