"""CUDA source assembly and translation from compiler lines to package files.

Each kernel file in backends/kernel/ uses standard #include "common/..." directives.
bundle_cuda() expands them into a self-contained translation unit with #line markers so
NVRTC, clang++ and GPU profilers report original package-relative file names and lines.
"""

import re

from ..foundation import dependencies, paths
from ..foundation.harmonics import count

_LINE_DIRECTIVE = re.compile(r'^[ \t]*#[ \t]*line[ \t]+([0-9]+)[ \t]+"([^"]+)"')


def kernel_source(L=32, combine=False, *, entries=None):
    """Assemble selected CUDA entry files (or all kernels when entries is None) with SH_L/SH_COMBINE."""
    count(L)  # E_SH_L
    code = paths.kernel_bytes().decode('utf-8') if entries is None else paths.bundle_cuda(*entries)
    head = (f'#define SH_L {L}\n' if L != 32 else '') + ('#define SH_COMBINE\n' if combine else '')
    return head + code


def _line_map(source):
    """Build a list of (physical_start, physical_end, path, logical_start) segments from #line markers."""
    segments = []
    cur_path = None
    cur_phys = 0
    cur_logical = 0
    lines = source.splitlines()
    for phys, text in enumerate(lines, 1):
        match = _LINE_DIRECTIVE.match(text)
        if match:
            if cur_path is not None and phys > cur_phys:
                segments.append((cur_phys, phys - 1, cur_path, cur_logical))
            cur_logical = int(match.group(1))
            cur_path = match.group(2)
            cur_phys = phys + 1
    if cur_path is not None and len(lines) >= cur_phys:
        segments.append((cur_phys, len(lines), cur_path, cur_logical))
    return segments


def _locate(line, segments):
    for start, end, path, logical in segments:
        if start <= line <= end:
            return path, logical + (line - start)
    return None


def kernel_location(line, L=32, combine=False, *, refracted=False, entries=None):
    """Map a one-based physical line in the assembled source to (package_path, one_based_line)."""
    count(L)
    source = kernel_source(L, combine=combine, entries=entries)
    if refracted:
        tail = (paths.PKG / dependencies.REFRACTED_CUDA_SOURCE).read_text(encoding='utf-8')
        source = f'{source}\n#line 1 "{dependencies.REFRACTED_CUDA_SOURCE}"\n{tail}'
    location = _locate(line, _line_map(source))
    if location is None:
        raise ValueError(f'Line {line} is outside the CUDA source parts')
    return location


def source_locations(source, lines):
    """Map physical line numbers of an NVRTC source string using its embedded #line markers."""
    known = set(dependencies.CUDA_PARTS) | {dependencies.REFRACTED_CUDA_SOURCE}
    segments = [seg for seg in _line_map(source) if seg[2] in known]
    if not segments:
        return {}
    return {line: loc for line in lines if (loc := _locate(line, segments))}


def note_compile_error(error):
    """Annotate diagnostics referencing the synthetic program name with package file locations.

    With #line directives NVRTC already reports package-relative paths directly; this fallback
    covers diagnostics still keyed by the synthetic program name (e.g. wrapper/preamble lines).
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
