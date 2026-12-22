"""Comparison in a checkout and one production CUDA round trip."""

import runpy
import subprocess
import sys
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from sosfuse2.foundation import paths
from sosfuse2.tests.test_launch_split import kernel as launch_budget

TOOL = paths.PKG.parents[1] / 'tools/try_kernel.py'
pytestmark = pytest.mark.skipif(not TOOL.is_file(), reason='try_kernel.py requires a source checkout')


def test_comparison(capsys):
    tool = runpy.run_path(str(TOOL))
    locations = tool['entry_locations']()
    for name in ('sos_fast_slim', 'sos_vprod_direct', 'sos_fused', 'sh_direction_table', 'vp_source_nonzero'):
        assert locations[name]
        for file, line in locations[name].items():
            source = (paths.PKG / 'backends/kernel' / file).read_text()
            assert name in source.splitlines()[line - 1]
    key = 'warm/sos_fast_slim'
    before = [{key: t} for t in (11, 12, 13)]
    ref = dict(warm=np.array([1., 0.]))
    errors = tool['compare'](ref, dict(warm=np.array([1.0005, 1e-15])))
    assert tool['report'](before, [{key: 11.5}], errors, 'sos_fast_slim')
    text = capsys.readouterr().out
    assert f"fast_warm.cu:{locations['sos_fast_slim']['fast_warm.cu']}" in text
    assert all(s in text for s in ('before', 'now', 'relative error', key, 'ok', 'No difference'))
    assert tool['change']([100., 100., 100.], [99.4, 99.4, 99.4])[1] == 'no difference'  # within run-to-run scatter
    errors = tool['compare'](ref, dict(warm=np.array([1.01, 0.])))
    assert errors['warm'][0] == pytest.approx(.01)
    assert not tool['report'](before, [{key: 9}], errors, None)
    text = capsys.readouterr().out
    assert 'FAIL' in text and '-25.0%' in text and 'Faster, but outside tolerance' in text
    with pytest.raises(SystemExit, match='driver changed.*--rebase'):
        tool['check_settings'](dict(driver=1), dict(driver=2))


def test_fused_locations(capsys):
    tool = runpy.run_path(str(TOOL))
    budget = launch_budget({'SOSFUSE2_DEVICE_PROFILE': 'mac'}, seconds=[.001] * 4)
    budget.freeze_sizing()
    profile = tool['Profile'](SimpleNamespace(budget=budget, xp=budget.xp))
    times, ranges = defaultdict(float), []
    for stage, flags in [('first', ('-DFAST_FIRST',)), ('warm', ()), ('view', ('-DFAST_FIRST',)), ('view', ())]:
        raw = Mock(options=flags)
        raw.name = 'sos_fused'
        budget.timed_launch('transport', raw, (1,), (32,), (), 0, 1)
        profile.collect(stage, times, ranges)
    assert times['view/sos_fused'] == 2
    assert ranges[0] == ['first', 'transport', 'sos_fused', 0, 1]
    assert tool['report'](None, [times], {}, None, profile.fused_files)
    rows = {line.split()[0]: line for line in capsys.readouterr().out.splitlines() if '/sos_fused' in line}
    assert 'first_light.cu:' in rows['first/sos_fused'] and 'fused_transport.cu:' not in rows['first/sos_fused']
    assert 'fused_transport.cu:' in rows['warm/sos_fused'] and 'first_light.cu:' not in rows['warm/sos_fused']
    assert 'first_light.cu:' in rows['view/sos_fused'] and 'fused_transport.cu:' in rows['view/sos_fused']


@pytest.mark.heavy
def test_cuda_try_kernel(synthetic_minor_work):
    cp = pytest.importorskip('cupy', reason='CuPy is unavailable')
    if not cp.is_available():
        pytest.skip('CUDA device is unavailable')
    from sosfuse2.atmosphere import density

    density.asset_path()  # Allow the suite to recognize missing offline IPRT inputs before starting a child.
    cmd = [sys.executable, str(TOOL), '--repeat', '1']
    first = subprocess.check_output(cmd, text=True)
    assert 'Baseline saved' in first
    with np.load(synthetic_minor_work / 'try_kernel/baseline.npz') as baseline:
        assert baseline['source'].shape[-1] == 15
    again = subprocess.check_output(cmd, text=True)
    assert all(stage + '/' in again for stage in ('first', 'ground', 'warm', 'view'))
    assert 'all outputs within tolerance' in again
