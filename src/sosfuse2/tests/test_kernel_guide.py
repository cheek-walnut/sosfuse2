"""Kernel part assembly, compiler line mapping and offline CUDA diagnostic checks.

These tests verify CUDA_PARTS ordering, preprocessor closure per part, NVRTC diagnostic line mapping,
and offline compilation cases in tools/check_cuda.py. They need no CUDA libraries.
Tests that read tools/ skip from an installed copy.
Run: python -m pytest -q src/sosfuse2/tests/test_kernel_guide.py
"""

import re
import runpy

import pytest

from sosfuse2.backends.cuda_source import kernel_location
from sosfuse2.foundation import dependencies, paths

ROOT = paths.PKG.parent.parent
MARKER = re.compile(r'^(    )?// ---- (.+) ----$')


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
    assert set(parts) == {p.relative_to(paths.PKG).as_posix() for p in (paths.PKG / 'backends/kernel').glob('*.cu')}
    assert len(parts) == len(set(parts)) and set(parts) <= dependencies.FILES.keys()
    line = 1
    for part in parts:
        lines = (paths.PKG / part).read_text(encoding='utf-8').splitlines(keepends=True)
        # Parse each part separately so a conditional cannot close in another file.
        _check_balanced_directives(''.join(lines))
        assert lines[-1].endswith('\n')
        if line > 1:
            assert MARKER.fullmatch(lines[0].rstrip()) and lines[0].startswith('//')
        assert kernel_location(line) == (part, 1)
        line += len(lines)
        assert kernel_location(line + 1, 16, True) == (part, len(lines))
    for outside in (1, 2, line + 2):
        with pytest.raises(ValueError):
            kernel_location(outside, 16, True)


@pytest.mark.parametrize('refracted', [False, True])
def test_raw_compile_keeps_exception_and_reports_source_lines(refracted):
    from types import SimpleNamespace
    from sosfuse2.backends.cuda_source import kernel_source
    from sosfuse2.solve.refracted_transport import ray_source
    from sosfuse2.solve.transport_program import compile_entry

    code = ray_source(16) if refracted else kernel_source(16, combine=True)
    compiled = '#include <workaround.h>\n// header\n' + code
    part = dependencies.REFRACTED_CUDA_SOURCE if refracted else 'backends/kernel/fast_math.cu'
    offset = compiled.index((paths.PKG / part).read_text(encoding='utf-8'))
    line = compiled.count('\n', 0, offset) + 3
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


def test_compiler_notes_require_the_matching_translation_unit():
    from sosfuse2.backends.cuda_source import kernel_source, note_compile_error

    for text in ('unrelated', '#line 32 "elsewhere.cu"\n' + kernel_source(), kernel_source()[1:]):
        error = ValueError('kernel.cu(1000): error')
        error.backend, error.source, error.name = 'nvrtc', text, 'kernel.cu'
        note_compile_error(error)
        assert not hasattr(error, '__notes__')


def test_offline_cuda_programs_and_diagnostics(monkeypatch):
    """Use the assembled bytes as the oracle for generated lines and the appended refracted source."""
    if not (ROOT / 'pyproject.toml').is_file():
        pytest.skip('tools/check_cuda.py is in the source checkout')
    # A contributor can run the offline matrix in a shell configured for a real solver.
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
            parts = ['backends/kernel/fast_math.cu']
            if case.role == 'refracted':
                parts.append(dependencies.REFRACTED_CUDA_SOURCE)
        for part in parts:
            text = (paths.PKG / part).read_text(encoding='utf-8')
            offset = source.count('\n', 0, source.index(text))
            for line in (1, len(text.splitlines())):
                error = f'kernel.cu({offset + line}): error: invalid token'
                assert tool['remap_log'](case, error) == f'{part}({line}): error: invalid token', name


def test_offline_log_uses_the_compiled_text():
    if not (ROOT / 'pyproject.toml').is_file():
        pytest.skip('tools/check_cuda.py is in the source checkout')
    tool = runpy.run_path(str(ROOT / 'tools/check_cuda.py'))
    case = tool['Case']()
    source, _ = case.program()
    part = 'backends/kernel/ray_paths.cu'
    code = (paths.PKG / part).read_text(encoding='utf-8')
    compiled = '#define EXTRA 1\n\n' + source
    line = compiled.count('\n', 0, compiled.index(code)) + 2
    log = f'kernel.cu({line}): error\nother_kernel.cu({line}): warning\nkernel.cu(1): header'
    remap = tool['remap_log']
    assert remap(case, log, compiled) == log.replace(f'kernel.cu({line})', f'{part}(2)', 1)
    assert remap(case, log, compiled.replace(code, '')) == log
    assert remap(case, log, '#line 4\n' + source) == log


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
