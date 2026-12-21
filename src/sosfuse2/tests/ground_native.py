"""Host execution of the actual first-light ground stage with a complete warp.

The scalar oracle evaluates each direction independently. The host warp uses
blocking barriers and real lane exchange; this is not a CUDA scheduling test.
"""

import json
from pathlib import Path
import subprocess

from sosfuse2.checks import testkit


def check_ground(tmp_path, waves, phase, clocks, mie, kernel=None):
    """Compile/link and execute one disabled-SH variant; return measured error."""
    compiler = testkit.require_tool('clang++')
    source = Path(__file__).with_suffix('.cpp')
    binary = tmp_path / 'ground'
    if kernel is None:
        testkit.write_kernel(tmp_path)
    else:
        (tmp_path / 'kernel.cu').write_bytes(kernel.read_bytes())
    flags = [f'-DFW={waves}', f'-DSH_L={32 if clocks else 16}', '-DSTRATO', '-DK_FIRST=1', f'-DK_PHASE={phase}', '-DK_BOUNDARY=0']
    if clocks:
        flags.append('-DEXP_SECTION_CLOCKS')
    if mie:
        flags.append('-DTROPO_MIE')
    cmd = [compiler, '-std=c++17', '-O2', '-ffp-contract=off', '-pthread', *flags, '-I', str(tmp_path), str(source), '-o', str(binary)]
    compiled = subprocess.run(cmd, text=True, capture_output=True, check=False, timeout=60)
    (tmp_path / 'compile.log').write_text(compiled.stdout + compiled.stderr)
    assert compiled.returncode == 0, 'E_GROUND_LINK: ' + compiled.stderr
    run = subprocess.run([str(binary)], text=True, capture_output=True, check=False, timeout=30)
    (tmp_path / 'run.log').write_text(run.stdout + run.stderr)
    assert run.returncode == 0, f'E_GROUND_RESULT: exit={run.returncode}\n{run.stdout}{run.stderr}'
    measured = json.loads(run.stdout)
    (tmp_path / 'result.json').write_text(json.dumps(measured, indent=2) + '\n')
    return measured
