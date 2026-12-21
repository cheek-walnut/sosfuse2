"""jobs.run_storage.verify_pack: a valid pack passes, a zstd failure keeps its exit code and stderr, an earlier reason wins.

CPU only. A fake `zstd` on PATH (a small Python script) replays a plain tar so the test needs no zstd and can force the
failure path deterministically; the real-zstd case runs only when zstd is installed.
"""

import hashlib
import io
import json
import os
import sys
import tarfile
from unittest.mock import Mock

import pytest

from sosfuse2.jobs import run_storage
from sosfuse2.solve import configuration
from sosfuse2.checks import testkit

MEMBERS = ('table.npz', 'meta.json', 'preview_m03.png', 'preview_m06.png')


def plain_tar(path, signature, members=MEMBERS, **metadata):
    if 'contract' not in metadata:
        metadata.setdefault('record_format', configuration.RECORD_FORMAT)
    with tarfile.open(path, 'w') as t:
        for name in members:
            data = json.dumps(dict(complete=True, signature=signature, **metadata)).encode() if name == 'meta.json' else b'x' * 4096
            info = tarfile.TarInfo(name)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
    return path


def fake_zstd(tmp_path, monkeypatch, exit_code=0, stderr=''):
    """`zstd -q -dc <file>` that writes <file> unchanged (a plain tar), then exits with exit_code."""
    bindir = tmp_path / 'bin'
    bindir.mkdir()
    script = bindir / 'zstd'
    script.write_text(
        f'#!{sys.executable}\nimport sys\n'
        'data = sys.stdin.buffer.read() if "-c" in sys.argv else open(sys.argv[-1], "rb").read()\n'
        'sys.stdout.buffer.write(data)\n'
        f'sys.stdout.flush()\nsys.stderr.write({stderr!r})\nsys.exit({exit_code})\n'
    )
    script.chmod(0o755)
    monkeypatch.setenv('PATH', f'{bindir}{os.pathsep}{os.environ["PATH"]}')


@pytest.mark.parametrize('metadata', [{}, {'settings': None}])
def test_valid_pack_passes(tmp_path, monkeypatch, metadata):
    fake_zstd(tmp_path, monkeypatch)
    run_storage.verify_pack(plain_tar(tmp_path / 'p.tar', 'sig', **metadata), 'sig')


@pytest.mark.parametrize('metadata, accepted', [
    *[({'contract': version}, True) for version in ('v3', 'v4', 'v5')],  # the key of 1.0.0 to 1.16.1, which wrote v4 and v5
    ({'record_format': 'v6'}, True),
    ({'record_format': 'v6', 'contract': 'v2'}, True),  # the current key wins
    ({'contract': 'v2'}, False),
    ({'record_format': 'v7'}, False),
    ({'record_format': None}, False),
])
def test_table_format_must_be_supported(tmp_path, monkeypatch, metadata, accepted):
    fake_zstd(tmp_path, monkeypatch)
    packed = plain_tar(tmp_path / 'p.tar', 'sig', **metadata)
    if accepted:
        run_storage.verify_pack(packed, 'sig')
    else:
        with pytest.raises(RuntimeError, match='E_PACK_VERIFY: unsupported table format'):
            run_storage.verify_pack(packed, 'sig')


def test_zstd_failure_reports_exit_code_and_stderr(tmp_path, monkeypatch):
    fake_zstd(tmp_path, monkeypatch, exit_code=3, stderr='corrupted block detected')
    with pytest.raises(RuntimeError, match=r'E_PACK_VERIFY: zstd decode failed \(exit 3: corrupted block detected\)'):
        run_storage.verify_pack(plain_tar(tmp_path / 'p.tar', 'sig'), 'sig')


def test_zstd_failure_before_tar_header_keeps_decoder_and_reader_errors(tmp_path, monkeypatch):
    fake_zstd(tmp_path, monkeypatch, exit_code=3, stderr='unsupported format')
    packed = tmp_path / 'p.tar.zst'
    packed.touch()
    with pytest.raises(RuntimeError, match=r'E_PACK_VERIFY: zstd decode failed \(exit 3: unsupported format\)') as caught:
        run_storage.verify_pack(packed, 'sig')
    assert 'ReadError: empty file' in str(caught.value)
    assert isinstance(caught.value.__cause__, tarfile.ReadError)


@pytest.mark.parametrize(
    'members',
    [MEMBERS[:-1], MEMBERS + ('other.png',), MEMBERS + ('table.npz',), MEMBERS + ('meta.json',)],
    ids=['missing', 'extra', 'duplicate-table', 'duplicate-meta'],
)
def test_manifest_requires_each_product_once(tmp_path, monkeypatch, members):
    fake_zstd(tmp_path, monkeypatch)
    packed = plain_tar(tmp_path / 'p.tar', 'sig', members)
    with pytest.raises(RuntimeError, match='E_PACK_VERIFY: members or identity'):
        run_storage.verify_pack(packed, 'sig')


def test_drain_record_padding_larger_than_the_decoder_pipe(tmp_path, monkeypatch):
    fake_zstd(tmp_path, monkeypatch)
    packed = plain_tar(tmp_path / 'p.tar', 'sig', tuple(reversed(MEMBERS)))
    with packed.open('ab') as stream:
        stream.write(bytes(2 * 1024 * 1024))
    run_storage.verify_pack(packed, 'sig')


def test_identity_error_is_not_masked_by_the_exit_code(tmp_path, monkeypatch):
    fake_zstd(tmp_path, monkeypatch, exit_code=3)
    with pytest.raises(RuntimeError, match='E_PACK_VERIFY: members or identity'):
        run_storage.verify_pack(plain_tar(tmp_path / 'p.tar', 'sig'), 'other')


def test_real_zstd_round_trip(tmp_path):
    testkit.require_tool('zstd')
    import subprocess

    tar = plain_tar(tmp_path / 'p.tar', 'sig')
    packed = tmp_path / 'p.tar.zst'
    subprocess.run(['zstd', '-q', '-f', str(tar), '-o', str(packed)], check=True)
    run_storage.verify_pack(packed, 'sig')


def test_exported_batch_checks_loose_and_archived_first_order(tmp_path, monkeypatch, capsys):
    import numpy as np
    from sosfuse2.atmosphere.components import canonical_state, physics, optics_state
    from sosfuse2.jobs import tables_from_sources as batch
    from sosfuse2.outputs import pack_state, radiance_table as rt

    fake_zstd(tmp_path, monkeypatch)
    out = tmp_path / 'out/state'
    out.mkdir(parents=True)
    state = dict(id='state', runnable=True, parameters={})
    states = tmp_path / 'states.json'
    states.write_text(json.dumps(dict(states=[state])))
    source = tmp_path / 'tmp/state/source.npz'
    source.parent.mkdir(parents=True)
    from types import SimpleNamespace

    raw = dict(export_first_order=True, view_shape=[1, 1])
    cfg = configuration.resolve_settings(configuration.settings_for(SimpleNamespace(reduced=True,
        settings_json=SimpleNamespace(read_text=lambda: json.dumps(raw)))), state)
    record = dict(settings=cfg, anderson_tol=.001, state=canonical_state(state), backend='numpy', polarization_model='depolarizing')
    np.savez(source, wavelength_nm=cfg['wavelengths_nm'], source_record=json.dumps(record), source=np.ones((1, 1, 1)))
    monkeypatch.setattr(pack_state, 'previews', lambda path: None)
    monkeypatch.setattr(sys, 'argv', ['batch', '--states', str(states), '--work-roots', str(tmp_path),
                                     '--backend', 'numpy', '--reduced'])
    for key in batch.THREAD_KEYS:
        monkeypatch.delenv(key, raising=False)
    axes = rt.restored_axes(cfg)
    wl, hs, el, az = axes
    signature, _ = batch.signature_of(state, 'numpy', True, wl, hs, len(el), len(az), cfg)
    data = np.ones((len(axes[1]), 1, 1, 1), 'f4')
    first = rt.save_first_order(out, [data], *axes)
    table = out / 'first_order.npz'
    rt.save_table(out / 'table.npz', data, *axes)
    meta = dict(complete=True, record_format=configuration.RECORD_FORMAT, signature=signature, physics=physics(),
                optics_state=optics_state(state), settings=cfg, anderson_tol=.001, id=state['id'],
                parameters=state['parameters'], mode='reduced-validation', backend='numpy',
                table_method=dict(runner='tables_from_sources'), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), **first)
    meta_file = out / 'meta.json'
    meta_file.write_text(json.dumps(meta))
    for name in ('preview_m03.png', 'preview_m06.png'):
        (out / name).write_bytes(b'preview')
    pack = tmp_path / 'pack/state.tar.zst'
    with monkeypatch.context() as patch:
        other = plain_tar(tmp_path / 'other.tar', signature, (*MEMBERS, 'first_order.npz'),
                          settings=dict(export_first_order=True), first_order=dict(file='first_order.npz'))
        patch.setattr(pack_state, 'pack_state', lambda *args, **kwargs: other)
        assert batch.main() == 1
        assert 'E_PACK_VERIFY: archived radiance table differs' in capsys.readouterr().out
    assert batch.main() == 0  # a missing pack is recoverable
    assert batch.output_complete(out, pack)
    for version, accepted in (('v5', True), ('v7', False), (None, False)):
        meta_file.write_text(json.dumps(dict(meta, record_format=version)))
        assert batch.output_complete(out, pack) is accepted
    meta_file.write_text(json.dumps(meta))
    archive_bytes = pack.read_bytes()
    original_source = source.read_bytes()
    np.savez(source, wavelength_nm=cfg['wavelengths_nm'], source_record=json.dumps(record), source=np.zeros((1, 1, 1)))
    assert batch.main() == 1
    status = capsys.readouterr().out
    assert f'E_OUTPUT_IDENTITY: {out}: source digest differs or is missing.' in status
    assert 'rerun with a new --work-root or --out-name.' in status
    assert pack.read_bytes() == archive_bytes
    source.write_bytes(original_source)
    total = out / 'table.npz'
    with np.load(total) as archive:
        arrays = dict(archive)
    np.savez(total, **arrays)
    assert batch.main() == 0
    original_table = total.read_bytes()
    original_meta = meta_file.read_bytes()
    original_first = table.read_bytes()
    table.unlink()
    with monkeypatch.context() as patch:
        def rebuild(*args, first_order_out):
            rt.save_first_order(first_order_out, [data * 1.125], *axes)

        replay = Mock(side_effect=rebuild)
        patch.setattr(rt, 'restored_table', replay)
        repack = Mock(wraps=pack_state.pack_state)
        patch.setattr(pack_state, 'pack_state', repack)
        assert batch.main() == 1
        status = capsys.readouterr().out
        assert 'E_PACK_TABLE_MISMATCH: first_order.npz: max normalized difference 0.125 at solar elevation -3 deg' in status
        assert not table.exists()
        assert pack.read_bytes() == archive_bytes
        assert total.read_bytes() == original_table and meta_file.read_bytes() == original_meta
        replay.assert_called_once()

        def interrupted_rebuild(*args, first_order_out):
            rt.save_first_order(first_order_out, [data], *axes)
            raise RuntimeError('E_FIRST_ORDER_ARRAY: simulated replay failure')

        original_output = {path.name: path.read_bytes() for path in out.iterdir()}
        replay.side_effect = interrupted_rebuild
        assert batch.main() == 1
        assert 'E_FIRST_ORDER_ARRAY: simulated replay failure' in capsys.readouterr().out
        scratch = replay.call_args.kwargs['first_order_out']
        assert scratch.parent == out and not scratch.exists()
        assert {path.name: path.read_bytes() for path in out.iterdir()} == original_output
        assert pack.read_bytes() == archive_bytes

        def rebuild_within_tolerance(*args, first_order_out):
            rt.save_first_order(first_order_out, [data * 1.0005], *axes)
            assert (first_order_out / table.name).read_bytes() != original_first

        replay.side_effect = rebuild_within_tolerance
        assert batch.main() == 0 and table.read_bytes() == original_first
        assert replay.call_count == 3
        repack.assert_not_called()
        assert pack.read_bytes() == archive_bytes
    rt.save_table(out / 'table.npz', data * 2, *axes)
    assert batch.main() == 1 and 'E_PACK_VERIFY' in capsys.readouterr().out
    assert pack.read_bytes() == archive_bytes
    rt.save_table(out / 'table.npz', data, *axes)
    pack.write_bytes(b'bad archive')
    assert batch.main() == 1 and 'E_PACK_VERIFY' in capsys.readouterr().out
    assert pack.read_bytes() == b'bad archive'
    pack.write_bytes(archive_bytes)
    rt.save_first_order(out, [data * 2], *axes)
    assert not batch.output_complete(out, pack)
    with monkeypatch.context() as patch:
        patch.setattr(run_storage, 'verify_pack', Mock(side_effect=PermissionError('archive read denied')))
        repack = Mock(wraps=pack_state.pack_state)
        patch.setattr(pack_state, 'pack_state', repack)
        assert batch.main() == 1
        status = capsys.readouterr().out
        assert f'FAIL {tmp_path.name}/state: E_PACK_VERIFY: PermissionError: archive read denied' in status
        repack.assert_not_called()
    assert batch.main() == 1
    assert f'FAIL {tmp_path.name}/state: E_PACK_VERIFY: first-order table differs' in capsys.readouterr().out
    with tarfile.open(pack) as archive, np.load(io.BytesIO(archive.extractfile(table.name).read())) as saved:
        np.testing.assert_allclose(saved['radiance'], data, rtol=1e-6, atol=0)
    table.write_bytes(b'')
    assert not batch.output_complete(out, pack)
    meta_file.write_text('[]')
    assert not batch.output_complete(out, pack)


@pytest.mark.parametrize('inside_tolerance', [True, False])
def test_first_order_normalizes_by_elevation_at_tolerance_boundary(tmp_path, inside_tolerance):
    import numpy as np
    from sosfuse2.jobs.tables_from_sources import compare_first_order
    from sosfuse2.outputs import radiance_table as rt

    axes = [np.array(values) for values in ([450.], [-3., -6.], [10., 20.], [45.])]
    reference = np.array([[100., 0.], [1., 0.]], dtype='f4').reshape(2, 2, 1, 1)
    rebuilt = reference.copy()
    rebuilt[0, 1, 0, 0] = 0.01
    boundary = np.float32(1e-3)
    rebuilt[1, 1, 0, 0] = np.nextafter(boundary, np.float32(0)) if inside_tolerance else boundary
    archived_path = tmp_path / 'archived.npz'
    rebuilt_path = tmp_path / 'first_order.npz'
    rt.save_table(archived_path, reference, *axes)
    rt.save_table(rebuilt_path, rebuilt, *axes)
    if inside_tolerance:
        compare_first_order(archived_path, rebuilt_path)
    else:
        reason = r'E_PACK_TABLE_MISMATCH: first_order\.npz: max normalized difference .* at solar elevation -6 deg'
        with pytest.raises(ValueError, match=reason):
            compare_first_order(archived_path, rebuilt_path)


@pytest.mark.parametrize('include_solar_axis', [True, False])
def test_first_order_selects_solar_axis_by_name(tmp_path, monkeypatch, include_solar_axis):
    import numpy as np
    from sosfuse2.jobs.tables_from_sources import compare_first_order
    from sosfuse2.outputs import radiance_table as rt

    coords = dict(view_elevation_deg=[10., 20.])
    reference = np.array([[100., 0.], [0., 0.]], dtype='f4')
    if include_solar_axis:
        coords['solar_elevation_deg'] = [-3., -6.]
    else:
        coords['relative_azimuth_deg'] = [30., 60.]
    monkeypatch.setattr(rt, 'TABLE_AXES', tuple(coords))
    archived_path = tmp_path / 'archived.npz'
    rebuilt_path = tmp_path / 'first_order.npz'
    np.savez(archived_path, radiance=reference, units=rt.UNITS, **coords)
    np.savez(rebuilt_path, radiance=reference, units=rt.UNITS, **coords)
    compare_first_order(archived_path, rebuilt_path)

    rebuilt = reference.copy()
    rebuilt[1, 1] = 0.01
    np.savez(rebuilt_path, radiance=rebuilt, units=rt.UNITS, **coords)
    if include_solar_axis:
        with pytest.raises(ValueError, match=r'E_PACK_TABLE_MISMATCH: .* difference inf at solar elevation -6 deg'):
            compare_first_order(archived_path, rebuilt_path)
    else:
        compare_first_order(archived_path, rebuilt_path)


@pytest.mark.parametrize('settings', ['bad', [], False])
def test_pack_and_verify_reject_malformed_settings(tmp_path, monkeypatch, settings):
    from sosfuse2.outputs.pack_state import pack_state

    fake_zstd(tmp_path, monkeypatch)
    (tmp_path / 'meta.json').write_text(json.dumps(dict(complete=True, settings=settings)))
    with pytest.raises(ValueError, match='E_FIRST_ORDER_SETTINGS'):
        pack_state(tmp_path, tmp_path / 'pack')
    with pytest.raises(ValueError, match='E_FIRST_ORDER_SETTINGS'):
        run_storage.verify_pack(plain_tar(tmp_path / 'bad.tar', 'sig', settings=settings), 'sig')


@pytest.mark.parametrize('axis,axis_name', [
    (0, 'wavelength_nm'),
    (1, 'solar_elevation_deg'),
    (2, 'view_elevation_deg'),
    (3, 'relative_azimuth_deg'),
])
def test_first_order_requires_matching_coordinates(tmp_path, axis, axis_name):
    import numpy as np
    from sosfuse2.jobs.tables_from_sources import compare_first_order
    from sosfuse2.outputs import radiance_table as rt

    axes = [np.array([x]) for x in (450., -3., 10., 45.)]
    data = np.ones((1, 1, 1, 1), 'f4')
    rt.save_table(tmp_path / 'table.npz', data, *axes)
    axes[axis] += 1
    meta = rt.save_first_order(tmp_path, [data], *axes)
    assert not rt.first_order_complete(tmp_path, dict(settings=dict(export_first_order=True), **meta))
    with pytest.raises(ValueError, match=rf'E_PACK_TABLE_MISMATCH: first_order\.npz: axes differ \({axis_name}\)'):
        compare_first_order(tmp_path / 'table.npz', tmp_path / 'first_order.npz')


@pytest.mark.parametrize('compression', ['gzip', 'zstd'])
def test_pack_strips_tar_owners_and_worker_machine_details(tmp_path, monkeypatch, compression):
    from sosfuse2.outputs import pack_state

    fake_zstd(tmp_path, monkeypatch)
    monkeypatch.setenv('OMP_NUM_THREADS', '1')
    out = tmp_path / 'state'
    out.mkdir()
    worker = {'file': str(tmp_path / 'package' / '__init__.py'), 'pid': 427, 'version': '1.0', 'L': 16}
    data = json.dumps({
        'complete': True, 'signature': 'sig', 'record_format': configuration.RECORD_FORMAT,
        'gpu': 'device-id', 'timings': [{'solve_worker': worker}],
    })
    for name in MEMBERS:
        (out / name).write_text(data if name == 'meta.json' else 'stub')
    original = tarfile.TarFile.gettarinfo

    def with_owner(self, *args, **kwargs):
        info = original(self, *args, **kwargs)
        info.uid, info.gid, info.uname, info.gname = 42, 43, 'owner', 'group'
        return info

    monkeypatch.setattr(tarfile.TarFile, 'gettarinfo', with_owner)
    target = pack_state.pack_state(out, tmp_path / 'pack', compression, reuse_previews=True)
    with tarfile.open(target) as archive:
        meta = json.load(archive.extractfile('meta.json'))
        assert meta['timings'][0]['solve_worker'] == {'file': '__init__.py', 'version': '1.0', 'L': 16}
        assert 'gpu' not in meta
        assert all((m.uid, m.gid, m.uname, m.gname) == (0, 0, '', '') for m in archive)
    assert json.loads((out / 'meta.json').read_text())['timings'][0]['solve_worker']['pid'] == 427


def test_packing_an_earlier_output_keeps_its_format_key(tmp_path, monkeypatch):
    from sosfuse2.jobs.run_storage import invalidate_completed
    from sosfuse2.outputs import pack_state

    out = tmp_path / 'state'
    out.mkdir()
    for name in MEMBERS:
        (out / name).write_text('stub')
    (out / 'meta.json').write_text(json.dumps(dict(complete=True, signature='sig', contract='v5')))
    with tarfile.open(pack_state.pack_state(out, tmp_path / 'pack', 'gzip', reuse_previews=True)) as archive:
        packed = json.load(archive.extractfile('meta.json'))
    invalidate_completed(out)
    stored = json.loads((out / 'meta.json').read_text())
    assert stored['complete'] is False
    for meta in (packed, stored):
        assert meta['contract'] == 'v5' and 'record_format' not in meta


def test_published_pack_holds_the_tables_it_was_made_from(tmp_path, monkeypatch):
    """pack_output passes the digests of the loose tables, so an archive with other bytes under the same metadata fails."""
    from sosfuse2.jobs.run_storage import pack_output
    from sosfuse2.outputs import pack_state

    fake_zstd(tmp_path, monkeypatch)
    out = tmp_path / 'state'
    out.mkdir()
    (out / 'table.npz').write_bytes(b'x' * 4096)
    (out / 'meta.json').write_text('{}')
    packed = plain_tar(tmp_path / 'p.tar', 'sig')
    monkeypatch.setattr(pack_state, 'pack_state', lambda *args, **kwargs: packed)
    assert pack_output(out, tmp_path, 0.0, 'sig', verify=run_storage.verify_pack) == packed
    (out / 'table.npz').write_bytes(b'y' * 4096)
    with pytest.raises(RuntimeError, match='E_PACK_VERIFY: archived radiance table differs'):
        pack_output(out, tmp_path, 0.0, 'sig', verify=run_storage.verify_pack)
    (out / 'table.npz').write_bytes(b'x' * 4096)
    first = dict(settings=dict(export_first_order=True), first_order=dict(file='first_order.npz'))
    packed = plain_tar(tmp_path / 'p.tar', 'sig', (*MEMBERS, 'first_order.npz'), **first)
    (out / 'first_order.npz').write_bytes(b'x' * 4096)
    (out / 'meta.json').write_text(json.dumps(first))
    pack_output(out, tmp_path, 0.0, 'sig', verify=run_storage.verify_pack)
    (out / 'first_order.npz').write_bytes(b'y' * 4096)
    with pytest.raises(RuntimeError, match='E_PACK_VERIFY: first-order table differs'):
        pack_output(out, tmp_path, 0.0, 'sig', verify=run_storage.verify_pack)
    packed = plain_tar(tmp_path / 'p.tar', 'sig')  # neither the table nor its setting
    with pytest.raises(RuntimeError, match='E_PACK_VERIFY: first-order setting differs'):
        pack_output(out, tmp_path, 0.0, 'sig', verify=run_storage.verify_pack)


@pytest.mark.parametrize('failure', ['member', 'compressor'])
def test_pack_failure_reaps_compressor_and_preserves_previous_archive(tmp_path, monkeypatch, failure):
    from sosfuse2.outputs import pack_state

    fake_zstd(tmp_path, monkeypatch, exit_code=17 if failure == 'compressor' else 0)
    out, pack = tmp_path / 'state', tmp_path / 'pack'
    out.mkdir()
    pack.mkdir()
    for name in MEMBERS:
        (out / name).write_bytes(b'stub')
    (out / 'meta.json').write_text(json.dumps(dict(complete=True, signature='sig', contract='v5')))
    original = {'state.tar.zst': b'earlier archive', 'state.tar.zst.tmp': b'unrelated'}
    for name, data in original.items():
        (pack / name).write_bytes(data)

    children = []
    start = pack_state.subprocess.Popen

    def launch(*args, **kwargs):
        child = start(*args, **kwargs)
        children.append(child)
        return child

    monkeypatch.setattr(pack_state.subprocess, 'Popen', launch)
    if failure == 'member':
        (out / 'preview_m06.png').unlink()
        expected = pytest.raises(FileNotFoundError, match='preview_m06')
    else:
        expected = pytest.raises(RuntimeError, match='E_PACK_ZSTD_FAILED: exit 17')
    with expected:
        pack_state.pack_state(out, pack, 'zstd', reuse_previews=True)
    child, = children
    assert child.returncode is not None
    assert {p.name: p.read_bytes() for p in pack.iterdir()} == original
