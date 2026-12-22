"""Kernel source inventory, #include bundling, #line mapping and offline CUDA diagnostic checks.

These tests verify CUDA_PARTS registration, preprocessor closure per file, #line location mapping,
per-role translation-unit isolation, and offline compilation cases in tools/check_cuda.py.
They need no CUDA libraries. Tests that read tools/ skip from an installed copy.
Run: python -m pytest -q src/sosfuse2/tests/test_kernel_guide.py
"""

import re
import runpy

import pytest

from sosfuse2.backends.cuda_source import kernel_location, kernel_source, note_compile_error
from sosfuse2.foundation import dependencies, paths

ROOT = paths.PKG.parent.parent


def code_only(text):
    """Blank comments while preserving line numbers and string/char literals."""
    out, n, i = list(text), len(text), 0
    while i < n:
        c = text[i]
        if c in '"\'':
            i += 1
            while i < n and text[i] not in (c, '\n'):
                i += 2 if text[i] == '\\' else 1
            i += 1
            continue
        if text.startswith('//', i):
            end = text.find('\n', i)
            while end > 0 and text[end - 1] == '\\':
                end = text.find('\n', end + 1)
            end = n if end < 0 else end
        elif text.startswith('/*', i):
            end = text.find('*/', i + 2)
            end = n if end < 0 else end + 2
        else:
            i += 1
            continue
        out[i:end] = [ch if ch == '\n' else ' ' for ch in text[i:end]]
        i = end
    return ''.join(out)


def _check_balanced_directives(text):
    depth, pending = 0, ''
    for line in code_only(text).split('\n'):
        if pending or re.match(r'\s*#', line):
            pending += line.rstrip('\\')
            if line.endswith('\\'):
                continue
            m = re.match(r'\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b', pending)
            pending = ''
            if not m:
                continue
            kind = m.group(1)
            if kind == 'endif':
                depth -= 1
                assert depth >= 0
            elif kind in ('if', 'ifdef', 'ifndef'):
                depth += 1
            else:
                assert depth > 0
    assert depth == 0


def test_kernel_parts_and_compiler_lines():
    parts = dependencies.CUDA_PARTS
    found = {
        p.relative_to(paths.PKG).as_posix()
        for p in (paths.PKG / 'backends/kernel').rglob('*')
        if p.suffix in ('.cu', '.cuh')
    }
    assert set(parts) == found
    assert len(parts) == len(set(parts)) and set(parts) <= dependencies.FILES.keys()
    for part in parts:
        lines = (paths.PKG / part).read_text(encoding='utf-8').splitlines(keepends=True)
        # Parse each file separately so a conditional cannot close in another file.
        _check_balanced_directives(''.join(lines))
        assert lines[-1].endswith('\n')

    # Verify #line mapping across the full assembled bundle.
    bundled = kernel_source(16, combine=True)
    for part in parts:
        marker = f'#line 1 "{part}"\n'
        assert marker in bundled, part
        first_body_line = bundled.count('\n', 0, bundled.index(marker) + len(marker)) + 1
        assert kernel_location(first_body_line, 16, True) == (part, 1)
    for outside in (1, 2, bundled.count('\n') + 5):
        with pytest.raises(ValueError):
            kernel_location(outside, 16, True)


@pytest.mark.parametrize('refracted', [False, True])
def test_raw_compile_keeps_exception_and_reports_source_lines(refracted):
    from types import SimpleNamespace
    from sosfuse2.solve.refracted_transport import ray_source
    from sosfuse2.solve.transport_program import compile_entry

    code = ray_source(16) if refracted else kernel_source(16, combine=True)
    compiled = '#include <workaround.h>\n// header\n' + code
    part = dependencies.REFRACTED_CUDA_SOURCE if refracted else 'backends/kernel/fast_warm.cu'
    marker = f'#line 1 "{part}"\n'
    line = compiled.count('\n', 0, compiled.index(marker) + len(marker)) + 3
    name = 'temporary (1).cubin.cu'
    message = f'{name}({line}): error: invalid token\nother.h(400): warning\n{name}(1): header'
    error = RuntimeError(message)
    error.backend, error.source, error.name = 'nvrtc', compiled, name

    def fail():
        raise error

    xp = SimpleNamespace(RawKernel=lambda *a, **kw: SimpleNamespace(compile=fail))
    with pytest.raises(RuntimeError) as caught:
        compile_entry(xp, 'test', (code, ()))
    assert caught.value is error and str(error) == message
    assert error.__notes__ == [f'NVRTC lines in sosfuse2\n  {line} -> {part}:3']


def test_compiler_notes_ignore_unknown_translation_units():
    for text in ('unrelated', '#line 32 "elsewhere.cu"\nint x = 0;\n'):
        error = ValueError('kernel.cu(2): error')
        error.backend, error.source, error.name = 'nvrtc', text, 'kernel.cu'
        note_compile_error(error)
        assert not hasattr(error, '__notes__')


def test_offline_cuda_programs_and_diagnostics(monkeypatch):
    """Verify every offline case isolates its role and maps diagnostics back to original files."""
    if not (ROOT / 'pyproject.toml').is_file():
        pytest.skip('tools/check_cuda.py is in the source checkout')
    monkeypatch.setenv('SOSFUSE2_KSPLIT', '3')
    monkeypatch.setenv('SOSFUSE2_DETERMINISTIC', '1')
    monkeypatch.setenv('SOSFUSE2_GROUND_SH_L', '32')
    tool = runpy.run_path(str(ROOT / 'tools/check_cuda.py'))
    for name, case in tool['CASES'].items():
        source, flags = case.program()
        options = tool['compiler_options'](flags, 'sm_89', resources=True)
        for flag in (b'--gpu-architecture=sm_89', b'--ftz=true', b'--ptxas-options=-v'):
            assert options.count(flag) == 1, name
        if isinstance(case, tool['Case']):
            assert '-DSOSFUSE2_DETERMINISTIC=0' in flags, name
        if isinstance(case, tool['Standalone']):
            parts = [case.path]
        else:
            parts = ['backends/kernel/common/profiles.cuh']
            if case.role == 'refracted':
                parts.append(dependencies.REFRACTED_CUDA_SOURCE)
                assert 'backends/kernel/fused_transport.cu' not in source
            elif case.role == 'lut':
                assert 'backends/kernel/strato_lut.cu' in source
                assert 'backends/kernel/fused_transport.cu' not in source
            elif case.role in ('direct', 'angular'):
                assert 'backends/kernel/fast_warm.cu' in source
                assert 'backends/kernel/fused_transport.cu' not in source
            elif case.first and case.ray_limit and not case.ground_sh and 'LAYERED_AIR' not in case.flags and 'EXP_SECTION_CLOCKS' not in case.flags:
                assert 'backends/kernel/first_light.cu' in source
                assert 'backends/kernel/fused_transport.cu' not in source
        for part in parts:
            if isinstance(case, tool['Standalone']):
                lines = (paths.PKG / part).read_text(encoding='utf-8').splitlines()
                for lineno in (1, len(lines)):
                    error = f'kernel.cu({lineno}): error: invalid token'
                    assert tool['remap_log'](case, error) == f'{part}({lineno}): error: invalid token', name
            else:
                marker = f'#line 1 "{part}"\n'
                phys_start = source.count('\n', 0, source.index(marker) + len(marker)) + 1
                error = f'kernel.cu({phys_start}): error: invalid token'
                assert tool['remap_log'](case, error) == f'{part}(1): error: invalid token', name


def test_offline_log_uses_the_compiled_text():
    if not (ROOT / 'pyproject.toml').is_file():
        pytest.skip('tools/check_cuda.py is in the source checkout')
    tool = runpy.run_path(str(ROOT / 'tools/check_cuda.py'))
    case = tool['Case']()
    source, _ = case.program()
    part = 'backends/kernel/common/geometry.cuh'
    marker = f'#line 1 "{part}"\n'
    compiled = '#define EXTRA 1\n\n' + source
    line = compiled.count('\n', 0, compiled.index(marker) + len(marker)) + 2
    log = f'kernel.cu({line}): error\nother_kernel.cu({line}): warning\nkernel.cu(1): header'
    remap = tool['remap_log']
    assert remap(case, log, compiled) == log.replace(f'kernel.cu({line})', f'{part}(2)', 1)
    assert remap(case, log, '#line 4 "unknown.cu"\nint x = 0;\n') == log


@pytest.mark.parametrize('status,size,ok', [(0, 1, True), (0, 0, False), (6, 0, False)])
def test_offline_compile_reports_each_program_and_releases_it(status, size, ok):
    if not (ROOT / 'pyproject.toml').is_file():
        pytest.skip('tools/check_cuda.py is in the source checkout')
    from types import SimpleNamespace

    tool = runpy.run_path(str(ROOT / 'tools/check_cuda.py'))
    destroyed = []
    handle = object()
    log = b'kernel.cu(2): diagnostic\0'

    def write_log(program, buffer):
        assert program is handle and len(buffer) == len(log)
        buffer[:] = log
        return (0,)

    def cubin_size(program):
        assert not status and program is handle
        return 0, size

    nvrtc = SimpleNamespace(
        nvrtcCreateProgram=lambda *args: (0, handle),
        nvrtcCompileProgram=lambda *args: (status,),
        nvrtcGetProgramLogSize=lambda program: (0, len(log)),
        nvrtcGetProgramLog=write_log,
        nvrtcGetCUBINSize=cubin_size,
        nvrtcDestroyProgram=lambda program: (destroyed.append(program),),
    )
    result, message = tool['compile_program'](nvrtc, 'metrics', 'sm_89', verbose=True, resources=False)
    assert result is ok and destroyed == [handle]
    assert message.startswith('metrics') and f'{dependencies.METRICS_CUDA_SOURCE}(2): diagnostic' in message
    assert ('empty cubin' in message) == (not status and not size)
