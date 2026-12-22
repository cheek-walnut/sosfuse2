"""Comparison in a checkout and one production CUDA round trip."""

import runpy
import subprocess
import sys

import numpy as np
import pytest

from sosfuse2.foundation import paths

TOOL = paths.PKG.parents[1] / 'tools/try_kernel.py'
pytestmark = pytest.mark.skipif(not TOOL.is_file(), reason='try_kernel.py requires a source checkout')


def test_comparison(capsys):
    tool = runpy.run_path(str(TOOL))
    key = 'warm/sos_fast_slim'
    before = [{key: t} for t in (11, 12, 13)]
    ref = dict(warm=np.array([1., 0.]))
    errors = tool['compare'](ref, dict(warm=np.array([1.0005, 1e-15])))
    assert tool['report'](before, [{key: 11.5}], errors, 'sos_fast_slim')
    text = capsys.readouterr().out
    assert all(s in text for s in ('before', 'now', 'relative error', key, 'ok', 'No difference'))
    assert tool['change']([100., 100., 100.], [99.4, 99.4, 99.4])[1] == 'no difference'  # within run-to-run scatter
    errors = tool['compare'](ref, dict(warm=np.array([1.01, 0.])))
    assert errors['warm'][0] == pytest.approx(.01)
    assert not tool['report'](before, [{key: 9}], errors, None)
    text = capsys.readouterr().out
    assert 'FAIL' in text and '-25.0%' in text and 'Faster, but outside tolerance' in text
    with pytest.raises(SystemExit, match='driver changed.*--rebase'):
        tool['check_settings'](dict(driver=1), dict(driver=2))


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
