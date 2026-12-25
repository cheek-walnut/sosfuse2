"""CPU and memory limits from host_limits.py. CPU only, stdlib and pytest.

HOME points at a temporary folder; sys.platform and physical_ram_gb are faked so the Linux host rule is reached.

Run: PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider src/sosfuse2/tests/test_host_limits.py
"""

from pathlib import Path

import pytest

from sosfuse2.foundation import available_cpus
from sosfuse2.foundation import host_limits as hl
from sosfuse2.jobs import queue_capacity

RIG_RAM_GB = 64.0


@pytest.fixture
def linux_rig(tmp_path, monkeypatch):
    """A Linux host with 64 GB RAM and an empty HOME; returns that HOME."""
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setattr(hl.sys, 'platform', 'linux')
    monkeypatch.setattr(hl, 'physical_ram_gb', lambda: RIG_RAM_GB)
    monkeypatch.setattr(hl, '_PROC_CGROUP', tmp_path / 'cgroup')
    monkeypatch.setattr(hl, '_PROC_MOUNTINFO', tmp_path / 'mountinfo')
    assert Path.home() == tmp_path
    return tmp_path


@pytest.fixture
def cgroup(linux_rig):
    mount = linux_rig / 'cgroup mount'
    mount.mkdir()
    escaped_mount = str(mount).replace(' ', r'\040')

    def setup(group='0::/parent/leaf', root='/', filesystem='cgroup2', options='rw'):
        hl._PROC_CGROUP.write_text(group + '\n')
        hl._PROC_MOUNTINFO.write_text(f'1 0 0:1 {root} {escaped_mount} rw - {filesystem} cgroup {options}\n')
        return mount

    return setup


def test_home_folders_do_not_change_the_cap(linux_rig):
    """Folders in HOME (the former protection markers) no longer lower the cap."""
    for parent in (linux_rig, linux_rig / 'tools'):
        (parent / 'gpu_guard').mkdir(parents=True)
    assert hl.rss_cap_gb() == 64.0


@pytest.mark.parametrize('nproc,expected', [(2, 2), (16, 3)])
def test_cpu_report_and_pools_see_the_same_parent_quota(cgroup, monkeypatch, nproc, expected):
    mount = cgroup()
    leaf = mount / 'parent' / 'leaf'
    leaf.mkdir(parents=True)
    (leaf / 'cpu.max').write_text('max 100000')
    (leaf.parent / 'cpu.max').write_text('350000 100000')
    (mount / 'cpu.max').write_text('600000 100000')
    monkeypatch.setattr(hl.os, 'sched_getaffinity', lambda pid: set(range(8)), raising=False)
    monkeypatch.setenv('OMP_NUM_THREADS', '1,2')

    def probe(command, *, env, text, timeout):
        assert command == ['nproc'] and 'OMP_NUM_THREADS' not in env
        assert text and timeout > 0
        return f'{nproc}\n'

    monkeypatch.setattr(available_cpus.subprocess, 'check_output', probe)
    assert hl.default_workers() == queue_capacity.cpu_budget() == 3
    assert available_cpus.cores() == (
        expected,
        dict(affinity=8, cgroup=3, nproc_without_omp=nproc, note_OMP_NUM_THREADS_set_to='1,2'),
    )


def test_optional_cpu_probe_cannot_zero_the_budget(linux_rig, monkeypatch):
    def denied(pid):
        raise PermissionError('no affinity')

    monkeypatch.setattr(hl.os, 'sched_getaffinity', denied, raising=False)
    monkeypatch.setattr(hl.os, 'cpu_count', lambda: 4)
    monkeypatch.delenv('OMP_NUM_THREADS', raising=False)
    monkeypatch.setattr(available_cpus.subprocess, 'check_output', lambda *a, **kw: '0\n')
    with pytest.warns(RuntimeWarning, match='W_CPU_PROBE: .*ValueError'):
        assert available_cpus.cores() == (4, {'cpu_count': 4})


def test_non_linux_keeps_six(linux_rig, monkeypatch):
    monkeypatch.setattr(hl.sys, 'platform', 'darwin')
    assert hl.rss_cap_gb() == hl.default_rss_gb(1) == hl.PROTECTED_RSS_GB == 6.0


def test_rig_uses_ram_rule(linux_rig):
    assert hl.rss_cap_gb() == min(hl.RIG_RSS_GB, RIG_RAM_GB) == 64.0


def test_mid_size_host_gets_ram_share(linux_rig, monkeypatch):
    """A mid-size host uses a share of physical memory."""
    monkeypatch.setattr(hl, 'physical_ram_gb', lambda: 32.0)
    assert hl.rss_cap_gb() == 24.0
    assert hl.default_rss_gb(1) == 24.0
    assert hl.default_rss_gb(2) == pytest.approx(12.8)


def test_small_host_gets_ram_share(linux_rig, monkeypatch):
    """Below 24 GB the cap is 0.8 x RAM; the per-process default splits the same share and stays at 6 or more."""
    monkeypatch.setattr(hl, 'physical_ram_gb', lambda: 16.0)
    assert hl.rss_cap_gb() == hl.default_rss_gb(1) == pytest.approx(12.8)
    assert hl.default_rss_gb(2) == pytest.approx(6.4)
    assert hl.default_rss_gb(4) == 6.0


def test_tiny_host_gets_ram_share_and_unknown_keeps_six(linux_rig, monkeypatch):
    """No floor under the RAM share: a limit above the RAM would never act. Unknown size keeps 6."""
    monkeypatch.setattr(hl, 'physical_ram_gb', lambda: 4.0)
    assert hl.rss_cap_gb() == hl.default_rss_gb(1) == pytest.approx(3.2)
    monkeypatch.setattr(hl, 'physical_ram_gb', lambda: 0.0)
    assert hl.rss_cap_gb() == hl.default_rss_gb(1) == 6.0


def test_run_file_limit_replaces_the_host_rule(linux_rig, monkeypatch):
    """The execution key rss_gb is the ceiling and the per-process default on every host; worker rules do not follow it."""
    monkeypatch.setattr(hl, 'physical_ram_gb', lambda: 16.0)
    assert hl.rss_cap_gb(12) == hl.default_rss_gb(1, 12) == hl.default_rss_gb(8, 12) == 12
    monkeypatch.setattr(hl.sys, 'platform', 'darwin')
    assert hl.rss_cap_gb(64) == hl.default_rss_gb(2, 64) == 64
    assert hl.rss_cap_gb(None) == 6.0
    assert hl.small_host()


def test_over_budget_text_never_raises():
    assert hl.over_budget_text(3_000_000_000, 2_000_000_000) == 'peak 3.00 GB > budget 2.00 GB (+50.0 %)'
    assert hl.over_budget_text(3_000_000_000, 0) == 'peak 3.00 GB > budget 0.00 GB'
    assert hl.over_budget_text(None, 'x') == "peak None > budget 'x'"
    record = dict(requested=3, effective=0, peak=3_000_000_000, budget=2_000_000_000, reason='r')
    assert hl.ksplit_fallback_warning(record, 'a') == (
        'WARNING KSPLIT fallback in state a: requested 3 -> 0, peak 3.00 GB > budget 2.00 GB (+50.0 %), r'
    )
    assert hl.ksplit_fallback_warning({}).startswith('WARNING KSPLIT fallback: requested None -> None, peak None')


def test_small_host_follows_platform_and_ram(linux_rig, monkeypatch):
    assert not hl.small_host()
    monkeypatch.setattr(hl, 'physical_ram_gb', lambda: 47.0)
    assert hl.small_host()
    monkeypatch.setattr(hl, 'physical_ram_gb', lambda: RIG_RAM_GB)
    monkeypatch.setattr(hl.sys, 'platform', 'darwin')
    assert hl.small_host()


def test_default_splits_ram_over_workers(linux_rig):
    """Divide 80% of usable RAM among processes, then apply the per-process floor and host cap.

    The total can exceed the budget when the floor applies."""
    assert hl.default_rss_gb(1) == pytest.approx(51.2)
    assert hl.default_rss_gb(4) == pytest.approx(12.8)
    assert hl.default_rss_gb(16) == 6.0


def test_cgroup_v2_uses_lowest_visible_ancestor_limit(cgroup, monkeypatch):
    mount = cgroup()
    leaf = mount / 'parent' / 'leaf'
    leaf.mkdir(parents=True)
    (mount / 'memory.max').write_text('32000000000\n')
    (leaf.parent / 'memory.max').write_text('12000000000\n')
    (leaf / 'memory.max').write_text('16000000000\n')
    assert hl.usable_ram_gb() == 12.0
    assert hl.rss_cap_gb() == hl.default_rss_gb(1) == pytest.approx(9.6)
    assert hl.default_rss_gb(2) == 6.0
    assert hl.small_host()


@pytest.mark.parametrize('value', [None, 'max\n', 'invalid', '96000000000'])
def test_cgroup_v2_falls_back_to_physical_ram(cgroup, value):
    mount = cgroup()
    (mount / 'parent' / 'leaf').mkdir(parents=True)
    if value is not None:
        (mount / 'memory.max').write_text(value)
    assert hl.usable_ram_gb() == RIG_RAM_GB
    assert hl.rss_cap_gb() == RIG_RAM_GB


@pytest.mark.parametrize(('group', 'root'), [('0::/', '/host/slice'), ('0::/../outside', '/')])
def test_cgroup_v2_namespace_root(cgroup, linux_rig, group, root):
    mount = cgroup(group=group, root=root)
    (mount / 'memory.max').write_text('4000000000\n')
    (linux_rig / 'memory.max').write_text('1000000000\n')
    assert hl.usable_ram_gb() == 4.0
    assert hl.rss_cap_gb() == hl.default_rss_gb(2) == pytest.approx(3.2)


def test_cgroup_v1_uses_memory_controller_and_ignores_unlimited(cgroup, monkeypatch):
    mount = cgroup(group='5:memory:/parent/leaf\n0::/parent/leaf', filesystem='cgroup', options='rw,memory')
    leaf = mount / 'parent' / 'leaf'
    leaf.mkdir(parents=True)
    (mount / 'memory.limit_in_bytes').write_text('9223372036854771712\n')
    limit = leaf.parent / 'memory.limit_in_bytes'
    limit.write_text('8000000000\n')
    assert hl.usable_ram_gb() == 8.0
    limit.unlink()
    monkeypatch.setattr(hl, 'physical_ram_gb', lambda: 0.0)
    assert hl.usable_ram_gb() is None
    assert hl.rss_cap_gb() == 6.0


@pytest.mark.parametrize(('ram', 'expected'), [(6, 1), (16, 2), (60, 16)])
def test_auto_workers_respects_cgroup_ram(cgroup, monkeypatch, ram, expected):
    mount = cgroup()
    (mount / 'memory.max').write_text(str(ram * 10**9))
    monkeypatch.setattr(queue_capacity, 'cpu_budget', lambda: 64)
    assert queue_capacity.auto_workers(64, 1) == expected
    if ram == 6:
        monkeypatch.setattr(queue_capacity, 'slot_workers', lambda states, persistent, environ, device: 2)
        assert queue_capacity.auto_workers(64, 1, backend='cupy') == 1


@pytest.mark.parametrize(('free_mib', 'expected'), [(20000, 1), (20800, 2)])
def test_resident_states_count_the_split_floor_in_the_unit_of_free_memory(monkeypatch, free_mib, expected):
    """Catches the split floor (decimal GB) being added to a per-state cost that divides free memory in GiB."""
    from sosfuse2.solve.solver_settings import SolverSettings

    monkeypatch.setattr(queue_capacity, 'gpu_memory', lambda environ: ('GPU', free_mib / 1024))
    environ = {}
    settings = SolverSettings.from_environment(environ)
    assert settings.transport.ksplit != 0
    assert queue_capacity.auto_gpu_active(4, 'cupy', environ, settings=settings) == expected
