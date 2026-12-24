#!/usr/bin/env python3
"""Batch: stored fused sources -> table.npz + meta.json + previews + zstd pack.

Scans stored sources and skips outputs that pass output_complete. Live workers and locked states are skipped.
Uses radiance_table.make_table (same rays, same kernel, same post-processing as
run_state) and sosfuse2.outputs.pack_state.pack_state.
The meta signature is this batch's own hash (state, backend, grid, code_hashes), not
run_metadata.signed_record: run_state refuses such an out_name
(E_OUTPUT_IDENTITY), so give these tables their own work root.
"""

import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import sys
import tarfile
import time
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

if __name__ == '__main__':
    sys.dont_write_bytecode = True
from sosfuse2.foundation import paths, run_file
from sosfuse2.foundation.atomic_io import write_json
from sosfuse2.foundation.content_identity import raw_sha
from sosfuse2.foundation.host_limits import THREAD_ENV as THREAD_KEYS
from sosfuse2.outputs.product_archive import FIRST_ORDER, TABLE

if TYPE_CHECKING:
    from ..outputs.source_records import SourceHeader


ARCHIVE_ERRORS = (OSError, ValueError, TypeError, KeyError, EOFError, zipfile.BadZipFile, zlib.error, tarfile.TarError)


def check_pack(out, pack, meta, restore=None):
    from .run_storage import verify_pack
    from ..atmosphere.spectral import check_meta_record
    from ..outputs.radiance_table import exports_first_order

    exported = exports_first_order(meta)
    first_sha = raw_sha(out / FIRST_ORDER) if exported and restore is None else None
    check_meta_record(meta)  # the loose metadata; verify_pack reads the archived copy
    try:
        verify_pack(
            pack,
            meta['signature'],
            export_first_order=exported,
            first_order_sha=first_sha,
            loose_table=out / TABLE,
            restore_first=restore,
        )
    except ARCHIVE_ERRORS as exc:
        raise RuntimeError(f'E_PACK_VERIFY: {type(exc).__name__}: {exc}') from exc


@dataclass(frozen=True, slots=True)
class _BatchSource:
    """One open file's digest, metadata and resolved inputs, including the legacy preset case."""

    sha256: str
    header: 'SourceHeader'
    state: dict
    external_optics: dict
    restored: dict | None

    @classmethod
    def read(cls, stream, state, args, settings):
        from ..atmosphere.components import optics_table_hashes
        from ..outputs import radiance_table as tf

        stream.seek(0)
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        stream.seek(0)
        header = tf.read_source_header(stream)
        state = tf.with_source_density(header, state)
        external = optics_table_hashes(state, external_only=True)
        restored = tf.restored_settings(header, state, args.reduced, args.backend, external, settings=settings)
        return cls(digest, header, state, external, restored)

    def signature(self, args):
        from ..outputs import radiance_table as tf

        wl, hs, el, az = tf.axes(args.reduced) if self.restored is None else tf.restored_axes(self.restored)
        return signature_of(
            self.state,
            args.backend,
            args.reduced,
            wl,
            hs,
            len(el),
            len(az),
            self.restored,
            self.external_optics,
        )


def check_identity(meta, source, args):
    """Verify the producer-specific signature against an already checked source header."""
    from ..atmosphere.components import (
        check_external_optics,
        check_same_state,
        external_optics_manifest,
        optics_state,
        physics,
    )
    from ..atmosphere.spectral import same_settings
    from ..outputs.source_records import check_source_identity, check_source_tol
    from .run_metadata import signed_record

    state, record, cfg = source.state, source.header.record, source.header.settings
    check_source_identity(record, state, args.backend)
    tol = check_source_tol(record, cfg)
    mode = 'reduced-validation' if args.reduced else 'full'
    if (
        meta.get('backend') != args.backend
        or meta.get('mode') != mode
        or meta.get('anderson_tol') != tol
        or meta.get('id') != state['id']
        or meta.get('parameters') != state.get('parameters')
    ):
        raise ValueError('state or settings differ')
    check_same_state(meta, dict(physics=physics(), optics_state=optics_state(state)))
    method = meta.get('table_method')
    producer = method.get('runner') if isinstance(method, dict) else None
    if producer == 'run_gpu_state_v3':
        model = cfg.get('polarization_model', 'depolarizing')
        signature, hashes = signed_record(state, cfg, args.backend, args.reduced, model, meta.get('derived'))
        if meta.get('polarization_model') != model:
            raise ValueError('polarization differs')
    elif producer == 'tables_from_sources':
        if meta.get('source_sha256') != source.sha256:
            raise ValueError('source digest differs or is missing')
        signature, hashes = source.signature(args)
    else:
        raise ValueError('unknown table producer')
    check_external_optics(record.get('external_optics_sha256', {}), external_optics_manifest(hashes))
    if (
        meta.get('signature') != signature
        or not isinstance(meta.get('settings'), dict)
        or not same_settings(meta['settings'], cfg)
    ):
        raise ValueError('signature or settings differ')


def compare_first_order(archived, rebuilt):
    import numpy as np
    from ..outputs.radiance_table import TABLE_AXES, read_table

    archived_axes, reference = read_table(archived)
    rebuilt_axes, actual = read_table(rebuilt)
    different = [name for name, a, b in zip(TABLE_AXES, archived_axes, rebuilt_axes) if not np.array_equal(a, b)]
    if different:
        raise ValueError(f'E_PACK_TABLE_MISMATCH: {rebuilt.name}: axes differ ({", ".join(different)})')

    solar_axis = TABLE_AXES.index('solar_elevation_deg') if 'solar_elevation_deg' in TABLE_AXES else None
    reduce_axes = None if solar_axis is None else tuple(i for i in range(reference.ndim) if i != solar_axis)
    reference = reference.astype('f8')
    delta = np.max(np.abs(actual - reference), axis=reduce_axes)
    magnitude = np.max(np.abs(reference), axis=reduce_axes)
    normalized = np.divide(delta, magnitude, out=np.where(delta == 0, 0.0, np.inf), where=magnitude != 0)
    maximum = normalized.max()
    if maximum > 1e-3:
        location = 'across the table'
        if solar_axis is not None:
            location = f'at solar elevation {archived_axes[solar_axis][normalized.argmax()]:g} deg'
        raise ValueError(
            f'E_PACK_TABLE_MISMATCH: {rebuilt.name}: max normalized difference {maximum:.9g} {location} exceeds 1e-3'
        )


def output_complete(out, pack, source=None, state=None, args=None, *, settings):
    from ..outputs import radiance_table as tf

    if not (out / TABLE).is_file() or not pack.is_file():
        return False
    try:
        meta = json.loads((out / 'meta.json').read_text())
        if not isinstance(meta, dict) or meta.get('complete') is not True or not tf.first_order_complete(out, meta):
            return False
        if source is not None:
            if state is None or args is None:
                return False
            with source.open('rb') as stream:
                check_identity(meta, _BatchSource.read(stream, state, args, settings), args)
        tf.read_table(out / TABLE)
        check_pack(out, pack, meta)
    except (RuntimeError, *ARCHIVE_ERRORS):
        return False
    return True


def _python_program(args):
    """(is module, program, index of its first argument) of a Python command line: the -m module or the script. None for
    any other program and for -c, - or an interactive interpreter, so an editor or `git diff` naming a runner file is
    not a worker (the .worker.lock taken in main() stays the guard for launches this does not recognise)."""
    if not args or not re.fullmatch(r'python[0-9.]*[a-z]?', Path(args[0]).name):
        return None
    i = 1
    while i < len(args):
        arg = args[i]
        if arg == '--check-hash-based-pycs':
            i += 2
        elif arg == '--':  # end of the interpreter options: the script follows
            return (False, args[i + 1], i + 2) if i + 1 < len(args) else None
        elif arg.startswith('--') or arg == '-':
            return None
        elif arg.startswith('-'):
            for j, flag in enumerate(arg[1:], 2):
                if flag in 'cmWX':  # options with a value: the rest of this argument or the next one
                    value, after = (arg[j:], i + 1) if arg[j:] else (args[i + 1] if i + 1 < len(args) else None, i + 2)
                    if flag == 'c' or value is None:
                        return None
                    if flag == 'm':
                        return True, value, after
                    i = after
                    break
            else:
                i += 1
        else:
            return False, arg, i + 1
    return None


def live_workers():
    """(work_root, output name) pairs of running state scripts or modules (Linux /proc)."""
    from .run_options import DEFAULT_ID, DEFAULT_WORK_ROOT

    options = argparse.ArgumentParser(add_help=False, allow_abbrev=False, exit_on_error=False)
    options.add_argument('--id', default=DEFAULT_ID)
    options.add_argument('--out-name')
    options.add_argument('--work-root', default=DEFAULT_WORK_ROOT)
    script = re.compile(r'(?:^|/)(?:run_gpu_state(?:_v[23])?\.py|jobs/run_state\.py)$')
    module = re.compile(r'sosfuse2\.(?:run_gpu_state_v3|jobs\.run_state)')
    owned = set()
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            raw = (proc / 'cmdline').read_bytes()
        except OSError:
            continue
        # NUL-terminated arguments; an empty argument is kept, it can be the value of an option (-X '').
        args = [x.decode(errors='replace') for x in raw.removesuffix(b'\0').split(b'\0')] if raw else []
        program = _python_program(args)
        if program is None or not (module.fullmatch(program[1]) if program[0] else script.search(program[1])):
            continue
        try:
            parsed, _ = options.parse_known_args(args[program[2] :])
            root = Path(parsed.work_root)
            if not root.is_absolute():
                root = (proc / 'cwd').resolve(strict=True) / root
            root = root.resolve()
        except (argparse.ArgumentError, OSError, ValueError):
            continue
        owned.add((str(root), parsed.out_name or parsed.id))
    return owned


def signature_of(state, backend, reduced, wl, hs, nr, nc, settings=None, external_optics=None):
    """Signature of a batch table: this module's own input dictionary hashed with the package code hashes."""
    from ..foundation.content_identity import package_hashes
    from sosfuse2.atmosphere.components import optics_table_hashes

    hashes = package_hashes()
    hashes.update(optics_table_hashes(state, external_only=True) if external_optics is None else external_optics)
    from ..outputs.radiance_table import query_signature

    return query_signature(state, backend, reduced, wl, hs, nr, nc, settings, hashes), hashes


def candidates(roots, ids):
    rows = []
    for root in roots:
        for source in sorted(root.glob('tmp/*/source.npz')):
            ident = source.parent.name
            if ids and ident not in ids:
                continue
            if not re.fullmatch('[A-Za-z0-9_-]+', ident):
                continue
            rows.append((root, ident, source))
    return rows


def process(root, ident, source, state, a, log, settings, environ):
    from .run_storage import output_identity_message

    try:
        with source.open('rb') as stream:
            return process_source(root, ident, source, stream, state, a, log, settings=settings, environ=environ)
    except (EOFError, zipfile.BadZipFile, zlib.error) as exc:
        reason = f'unreadable archive {source}: {type(exc).__name__}: {exc}'
        raise ValueError(output_identity_message(root / 'out' / ident, reason)) from exc
    except (KeyError, TypeError) as exc:
        raise ValueError(f'E_OUTPUT_PROCESS: {type(exc).__name__}: {exc}') from exc


def _handle_existing_output(root, ident, out, meta_path, stream, info, a, log, settings):
    from sosfuse2.outputs import radiance_table as tf
    from .run_storage import output_identity_message, pack_output, verify_pack

    if meta_path.exists():
        try:
            old = json.loads(meta_path.read_text())
        except (OSError, ValueError) as exc:
            raise ValueError(f'E_OUTPUT_META: cannot read {meta_path.name}: {type(exc).__name__}') from exc
        if not isinstance(old, dict):
            raise ValueError('E_OUTPUT_META: expected a metadata object')
        try:
            check_identity(old, info, a)
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(output_identity_message(out, str(exc))) from exc
        pack = root / 'pack' / f'{ident}.tar.zst'
        total = out / TABLE
        if total.exists():
            tf.read_table(total)
        if pack.exists():
            if not total.is_file():
                raise ValueError(output_identity_message(out, 'loose table missing'))
            first = out / FIRST_ORDER
            if tf.exports_first_order(old) and not first.exists():
                with TemporaryDirectory(dir=out) as directory:
                    scratch = Path(directory)
                    archived = scratch / 'archived.npz'
                    with archived.open('wb') as tmp:
                        check_pack(out, pack, old, tmp)
                    if old.get('complete') is not True or not tf.first_order_complete(out, old, first_path=archived):
                        raise ValueError('E_PACK_VERIFY: invalid archived first-order table')
                    stream.seek(0)
                    # Replay in scratch so a failed comparison cannot change the published tables.
                    tf.restored_table(
                        stream,
                        info.state,
                        info.restored,
                        root / 'tmp' / ident / 'prepare',
                        a.backend,
                        a.group,
                        a.batch,
                        log,
                        first_order_out=scratch,
                        settings=settings,
                    )
                    compare_first_order(archived, scratch / first.name)
                    archived.chmod(0o644)
                    os.replace(archived, first)
            else:
                check_pack(out, pack, old)
            if old.get('complete') is not True or not tf.first_order_complete(out, old):
                raise ValueError('E_PACK_VERIFY: incomplete loose output')
            return 'verified-existing'
        if (
            (out / FIRST_ORDER).is_file()
            and old.get('complete') is True
            and not tf.first_order_complete(out, old)
        ):
            raise ValueError('E_PACK_VERIFY: invalid loose first-order table')
        if old.get('complete') is True and total.is_file() and tf.first_order_complete(out, old):
            pack_output(out, root / 'pack', None, old['signature'], verify=verify_pack)
            return 'packed-existing'
    elif any(p.exists() for p in (out / TABLE, out / FIRST_ORDER, root / 'pack' / f'{ident}.tar.zst')):
        raise ValueError(output_identity_message(out, 'existing output has no metadata'))
    return None


def _batch_metadata(result, state, a, environment, *, source, source_sha, settings, signature, hashes, started, gpu):
    from ..outputs.radiance_table import UNITS
    from .run_metadata import table_method

    meta = result.metadata(state, a.backend, environment, recorded_settings=settings)
    meta.setdefault('stratosphere', state.get('stratosphere'))
    meta.setdefault('unsupported_parameters', ['stratosphere_tau550'])
    tolerance = 100 * meta['anderson_tol']
    meta.update(
        signature=signature,
        parameters=state['parameters'],
        mode='reduced-validation' if a.reduced else 'full',
        source_solve=None,
        source_file=str(source),
        source_sha256=source_sha,
        source_seconds=None,
        query_seconds=result.query_seconds,
        table_seconds=result.table_seconds,
        solver_create_seconds=result.create_seconds,
        elapsed_seconds=time.monotonic() - started,
        gpu=gpu,
        threads=a.threads,
        folding='mirror azimuth around solar plane; cell centers 0.5..179.5 in full mode',
        units=UNITS,
        convergence_scope=f'source and 35-box residual <={tolerance:g}% (stored source; solve stats in the worker log)',
        table_method=table_method('tables_from_sources', a),
        code_hashes=hashes,
    )
    return meta


def process_source(root, ident, source, stream, state, a, log, *, settings, environ):
    from sosfuse2.outputs import radiance_table as tf
    from .run_storage import output_identity_message, pack_output, verify_pack
    from sosfuse2.atmosphere.components import production_only
    from ..outputs.source_records import SourceArchiveError
    from sosfuse2.solve.configuration import numerical_record

    production_only()
    query_environment = numerical_record('query', environ, settings.columns)
    out = root / 'out' / ident
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    meta_path = out / 'meta.json'
    try:
        info = _BatchSource.read(stream, state, a, settings)
    except SourceArchiveError:
        raise
    except ValueError as exc:
        if meta_path.exists():
            raise ValueError(output_identity_message(out, str(exc))) from exc
        raise
    signature, hashes = info.signature(a)
    existing = _handle_existing_output(root, ident, out, meta_path, stream, info, a, log, settings)
    if existing is not None:
        return existing
    stream.seek(0)
    result = tf.evaluate_source(
        stream,
        info.state,
        info.restored,
        root / 'tmp' / ident / 'prepare',
        output=out / TABLE,
        backend=a.backend,
        reduced=a.reduced,
        group=a.group,
        batch=a.batch,
        log=log,
        settings=settings,
    )
    result.save(out / TABLE)
    meta = _batch_metadata(
        result,
        info.state,
        a,
        query_environment,
        source=source.relative_to(root),
        source_sha=info.sha256,
        settings=info.header.settings,
        signature=signature,
        hashes=hashes,
        started=started,
        gpu=environ.get('CUDA_VISIBLE_DEVICES'),
    )
    meta['run_inputs'] = a.run_inputs
    write_json(meta_path, meta)
    pack_output(out, root / 'pack', started, signature, verify=verify_pack)
    return (
        f'done create={result.create_seconds:.1f}s table={result.table_seconds:.1f}s '
        f'total={time.monotonic() - started:.1f}s'
    )


def parser():
    p = argparse.ArgumentParser(
        prog='python -m sosfuse2 tables_from_sources', description=__doc__ and __doc__.splitlines()[0]
    )
    p.add_argument(
        '--work-roots',
        type=Path,
        nargs='+',
        required=True,
        help='work roots to scan for tmp/<id>/source.npz; the outputs go to out/<id> and pack/ of the same root',
    )
    p.add_argument(
        '--states', type=Path, default=paths.ASSETS / 'states_v2.json', help='default: the packaged states_v2.json'
    )
    p.add_argument('--ids', nargs='+', help='only these state ids (default: every stored source of the work roots)')
    p.add_argument('--gpu', default=None, help='CUDA_VISIBLE_DEVICES for this process')
    p.add_argument(
        '--backend', choices=['cupy', 'numpy'], default='cupy', help='backend that solved the sources (default cupy)'
    )
    p.add_argument(
        '--reduced', action='store_true', help='the sources were solved on the reduced grid; required with numpy'
    )
    p.add_argument('--threads', type=int, default=4, help='value for the thread variables, 1 to 4 (default 4)')
    p.add_argument('--group', type=int, default=32, help='rays per CUDA block (default 32)')
    p.add_argument('--batch', type=int, default=25, help='solar elevations per launch (default 25)')
    p.add_argument(
        '--dry-run',
        action='store_true',
        help='print the states that would be processed, without checking for other batches, and change nothing',
    )
    from ..backends.flags_env import add_execution_file

    add_execution_file(p)
    return p


def main():
    p = parser()
    a = p.parse_args()
    if a.group < 1:
        p.error('E_TABLE_GROUP: group must be positive')
    if a.batch < 1:
        p.error('E_TABLE_BATCH: batch must be positive')
    if a.backend == 'numpy' and not a.reduced:
        p.error('numpy requires --reduced')
    if not 1 <= a.threads <= 4:
        p.error('threads 1..4')
    if not a.dry_run and not shutil.which('zstd'):
        raise RuntimeError('E_ZSTD_MISSING: install zstd (required by pack and verify)')
    values: dict[str, str] = dict.fromkeys(THREAD_KEYS, str(a.threads))
    if a.gpu is not None:
        values['CUDA_VISIBLE_DEVICES'] = a.gpu
    before = {key: os.environ.get(key) for key in values}
    os.environ.update(values)
    try:
        from ..backends.flags_env import read_execution
        from ..solve.solver_settings import SolverSettings

        environ = dict(os.environ)
        execution = read_execution(a, environ)
        settings = SolverSettings.resolve(execution.values, environ)
        a.run_inputs = run_file.record(environ, execution, settings)
        return _run(a, settings, environ)
    finally:
        for key, value in before.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _run(a, settings, environ):
    from ..solve.configuration import read_states, runnable_by_id

    states = runnable_by_id(read_states(a.states, True))
    roots = [r.resolve() for r in a.work_roots]
    live = live_workers() if Path('/proc').is_dir() else set()

    def log(message):
        print(message, flush=True)

    failed = False
    for root, ident, source in candidates(roots, set(a.ids or [])):
        out = root / 'out' / ident
        pack = root / 'pack' / f'{ident}.tar.zst'
        matches = states.get(ident, ())
        if len(matches) > 1:
            log(f'FAIL {root.name}/{ident}: E_STATE_ID: multiple runnable states in {a.states}')
            failed = True
            continue
        state = matches[0] if matches else None
        if state is not None and output_complete(out, pack, source, state, a, settings=settings):
            continue
        if (str(root), ident) in live:
            log(f'SKIP {root.name}/{ident}: live worker owns it')
            continue
        if state is None:
            log(f'SKIP {root.name}/{ident}: not a runnable state')
            continue
        if a.dry_run:
            log(f'WOULD {root.name}/{ident}')
            continue
        out.mkdir(parents=True, exist_ok=True)
        with (out / '.tables_from_sources.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                log(f'SKIP {root.name}/{ident}: locked by another batch')
                continue
            # run_state owns out/<id> through .worker.lock, and the live_workers() sample above is taken once and
            # not on every host, so the batch takes the same lock for the whole of process() and looks again once it holds it.
            with (out / '.worker.lock').open('a') as owner:
                try:
                    fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    log(f'SKIP {root.name}/{ident}: a worker owns the output (.worker.lock)')
                    continue
                if output_complete(out, pack, source, state, a, settings=settings):
                    log(f'SKIP {root.name}/{ident}: finished while waiting for the locks')
                    continue
                try:
                    log(
                        f'TABLES {root.name}/{ident} '
                        f'{process(root, ident, source, state, a, log, settings, environ)}'
                    )
                except (OSError, ValueError, RuntimeError) as e:
                    failed = True
                    log(f'FAIL {root.name}/{ident}: {e}')
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
