"""CUDA source assembly and translation from compiler lines to package files.

Preserve the bytes handed to the compiler. A CuPy compilation can prepend
headers to a string which already includes specialization definitions.
"""

import re

from ..foundation import dependencies, paths
from ..foundation.harmonics import count


def kernel_source(L=32, combine=False):
    """Prepend only SH_L and SH_COMBINE. The plain L32 build uses the exact bytes of kernel.cu."""
    count(L)  # E_SH_L
    code = paths.kernel_bytes().decode('utf-8')
    head = (f'#define SH_L {L}\n' if L != 32 else '') + ('#define SH_COMBINE\n' if combine else '')
    return head + code


def _sections(parts, prefix, *, refracted=None):
    """Yield the path, preceding line count and last line of each source part."""
    for path, text in parts:
        end = prefix + text.count('\n')
        yield path, prefix, end
        prefix = end
    if refracted is not None:
        # ray_source joins the assembled source and refracted.cu with an extra newline.
        prefix += 1
        yield dependencies.REFRACTED_CUDA_SOURCE, prefix, prefix + len(refracted.splitlines())


def _parts():
    for path in dependencies.CUDA_PARTS:
        yield path, (paths.PKG / path).read_bytes().decode('utf-8')


def _refracted():
    return (paths.PKG / dependencies.REFRACTED_CUDA_SOURCE).read_text(encoding='utf-8')


def _locate(line, sections):
    for path, offset, end in sections:
        if offset < line <= end:
            return path, line - offset
    return None


def kernel_location(line, L=32, combine=False, *, refracted=False):
    """Map a one-based compiler line, including optional generated definitions, to a file and line."""
    count(L)
    sections = _sections(_parts(), int(L != 32) + bool(combine), refracted=_refracted() if refracted else None)
    location = _locate(line, sections)
    if location is None:
        raise ValueError(f'Line {line} is outside the CUDA source parts')
    return location


def source_locations(source, lines):
    """Map lines of an actual NVRTC input, including any compiler-supplied prefix.

    Only label text identical to the current source files. A #line directive
    in the prefix makes physical line counts unreliable.
    """
    parts = list(_parts())
    prefix, body, suffix = source.partition(''.join(text for _, text in parts))
    if not body or re.search(r'^\s*#\s*line\b', prefix, re.MULTILINE):
        return {}
    tail = suffix[1:] if suffix.startswith('\n') and len(suffix) > 1 and suffix[1:] == _refracted() else None
    sections = tuple(_sections(parts, prefix.count('\n'), refracted=tail))
    return {line: location for line in lines if (location := _locate(line, sections))}


def note_compile_error(error):
    """Annotate only diagnostics for the same NVRTC input and the current checkout.

    CuPy exposes the actual input and program name on its compile exception.
    Leave the exception type, message and traceback intact, even when the
    source tree has changed or no matching line can be found.
    """
    if getattr(error, 'backend', None) != 'nvrtc':
        return
    source, name = getattr(error, 'source', None), getattr(error, 'name', None)
    if not isinstance(source, str) or not isinstance(name, str) or not name:
        return

    pattern = rf'^[ \t]*{re.escape(name)}\(([0-9]{{1,10}})\)'
    lines = dict.fromkeys(int(n) for n in re.findall(pattern, str(error), re.MULTILINE))
    if not lines:
        return
    try:
        mapped = source_locations(source, lines)
    except (OSError, UnicodeError) as exc:
        error.add_note(f'CUDA source locations unavailable ({type(exc).__name__})')
        return
    locations = [f'  {line} -> {path}:{local}' for line, (path, local) in mapped.items()]
    if locations:
        error.add_note('NVRTC lines in sosfuse2\n' + '\n'.join(locations))
