"""The guide to backends/kernel/ follows the code.

kernel.cu carries a map at its top, a marker line at the start of each section and a comment above each entry point
(a function the host launches by name). docs/KERNEL.md explains them and adds the tables a contributor needs to change
one part of the file. Those texts are generated from the code by the functions below, and these tests fail when the
code and the texts differ:

  - the map and the entry point comments in kernel.cu: sections, preprocessor conditions and sections used. They hold
    facts of kernel.cu alone, so a change of host code never changes the file;
  - in docs/KERNEL.md: the section numbers and names, and that each identifier a section row or the Transport
    paragraph lists occurs in the code of that section; the entry point table (section, sections used, the host
    functions that hold the entry point name as a string constant, all of them and only them, and tests); and the
    whole compile symbol table (symbols, where host code sets each one, default in the file, sections that read it).
    A table with two rows for one name fails.

Not checked: whether host code asks the compiler for the right entry point at each call, and the running text of
docs/KERNEL.md outside those tables, which is written by hand. The guide says so.
These tests assemble the offline compile cases and check how compiler diagnostics map back to the source files.
They need no CUDA libraries. Tests that read docs/ or tools/ skip from an installed copy.
From a source checkout, use PYTHONPATH=src python tools/refresh_kernel_guide.py --write to update the generated
text in place. To inspect the expected texts alone, run python -m sosfuse2.tests.test_kernel_guide.
Run: python -m pytest -q src/sosfuse2/tests/test_kernel_guide.py
"""

import ast
import re
import runpy
import textwrap

import pytest

from sosfuse2.backends import flags
from sosfuse2.backends.cuda_source import kernel_location
from sosfuse2.foundation import dependencies, paths

ROOT = paths.PKG.parent.parent
GUIDE = ROOT / 'docs/KERNEL.md'
MARKER = re.compile(r'^(    )?// ---- (.+) ----$')
WIDTH = 100
# Host folders searched for literal -D options and #define lines, and the literals there that belong to other compiled
# sources: the native CPU helper (solve/engine.py) and the visitor plan source (solve/ksplit_plan.py).
HOST_FOLDERS = ('solve', 'backends', 'foundation')
OTHER_PROGRAMS = {
    ('solve/engine.py', 'RIG_THREADS'),
    ('solve/ksplit_plan.py', 'SOSFUSE2_DETERMINISTIC'),
}
MAP_HEAD = (
    'Map of this file. tests/test_kernel_guide.py keeps the map, the section markers and the entry '
    'point comments in step with the code and prints them again after a change; docs/KERNEL.md '
    'explains how to use them. A section starts at a marker, a comment line of four dashes, the '
    'section name and four dashes, and ends at the next marker; markers indented by four spaces '
    'group the declarations in Transport. An entry point is a '
    'function the host launches by name. The comment above it gives the preprocessor conditions '
    'around it and the earlier sections whose names its section uses; docs/KERNEL.md lists the host '
    'functions that name it.'
)


def kernel_text():
    return paths.kernel_bytes().decode('utf-8')


def code_only(text):
    """The text with comments blanked; line numbers and columns are kept. It reads the text as the compiler does:
    string and character literals are kept whole, so comment marks inside them are code, and a // comment runs on
    through a backslash at the end of its line."""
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


def sections(text):
    """[(number, name, first line index, end line index)] of the top-level sections, and the indented markers as
    [(section number, name, line index)]."""
    lines = text.split('\n')
    top, inner = [], []
    for i, line in enumerate(lines):
        m = MARKER.match(line)
        if m and m.group(1):
            inner.append((len(top), m.group(2), i))
        elif m:
            top.append([len(top) + 1, m.group(2), i, len(lines)])
    for a, b in zip(top, top[1:]):
        a[3] = b[2]
    return [tuple(s) for s in top], inner


def section_of(top, line):
    return next((number for number, _, a, b in top if a <= line < b), 0)


def condition(text):
    """A preprocessor condition in words: no parentheses, so that no comment resembles a call or a directive."""
    text = re.sub(r'!\s*\(\s*defined\s*\(\s*(\w+)\s*\)\s*\)', r'\1 undefined', text)
    text = re.sub(r'!\s*defined\s*\(\s*(\w+)\s*\)', r'\1 undefined', text)
    text = re.sub(r'defined\s*\(\s*(\w+)\s*\)', r'\1 defined', text)
    text = text.replace('&&', 'and').replace('||', 'or').replace('!=', '<>')
    text = re.sub(r'!\s*', 'not ', text).replace('(', '[').replace(')', ']')
    return re.sub(r'\s+', ' ', text).strip()


def entry_points(text):
    """[dict(name, line, guards)] of the __global__ functions in file order. `guards` are the open conditional
    directives, outermost first; an #else or #elif branch negates the conditions before it."""
    stack, rows, pending = [], [], ''
    lines = code_only(text).split('\n')
    for i, line in enumerate(lines):
        if pending or re.match(r'\s*#', line):
            pending += line.rstrip('\\')
            if line.endswith('\\'):
                continue
            m = re.match(r'\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)$', pending)
            pending = ''
            if not m:
                continue
            kind, rest = m.group(1), m.group(2).strip()
            if kind == 'endif':
                stack.pop()
            elif kind in ('elif', 'else'):
                stack[-1][1].append(stack[-1][0])
                stack[-1][0] = rest if kind == 'elif' else None
            else:
                stack.append([{'if': rest, 'ifdef': f'defined({rest})', 'ifndef': f'!defined({rest})'}[kind], []])
            continue
        if '__global__' in line:
            head = ' '.join(lines[i : i + 3]).split('__global__', 1)[1]
            head = re.sub(r'__launch_bounds__\s*\([^)]*\)', ' ', head)
            name = [w for w in re.findall(r'(\w+)\s*\(', head) if w not in ('void',)][0]
            guards = []
            for current, earlier in stack:
                parts = [f'!({e})' for e in earlier] + ([current] if current is not None else [])
                guards.append(condition(' && '.join(parts)))
            rows.append(dict(name=name, line=i, guards=guards))
    assert not stack
    return rows


def defined_names(text, top):
    """({callable name: {section}}, {other name: {section}}): functions, and structs, aliases, constants and macros."""
    code = code_only(text)

    def spots(pattern):
        return [(m.group(1), section_of(top, code.count('\n', 0, m.start(1)))) for m in re.finditer(pattern, code)]

    calls, others = {}, {}
    for name, number in spots(r'__(?:device|global)__\b[^;{()]*?\b([A-Za-z_]\w*)\s*\('):
        if not name.startswith('__'):
            calls.setdefault(name, set()).add(number)
    for row in entry_points(text):  # a launch bound may stand between __global__ and the name
        calls.setdefault(row['name'], set()).add(section_of(top, row['line']))
    for pattern in (
        r'\bstruct\s+(?:__align__\(\d+\)\s+)?([A-Za-z_]\w*)',
        r'\busing\s+(\w+)\s*=',
        r'(?m)^constexpr\s+\w+\s+(\w+)',
        r'__constant__\s+\w+\s+(\w+)',
        r'(?m)^\s*#\s*define\s+(\w+)',
    ):
        for name, number in spots(pattern):
            others.setdefault(name, set()).add(number)
    return calls, others


def section_uses(text, top):
    """{section number: sorted numbers of the earlier sections whose names its code uses}. Section A uses section B
    when A holds a call of a function defined in B, or the name of a struct, alias, constant or macro defined in B,
    and A does not define that name itself. The match is by name and covers every preprocessor branch: it can name a
    section too many, and it does not follow a name that A also defines itself (an overload)."""
    calls, others = defined_names(text, top)
    lines = code_only(text).split('\n')
    uses = {}
    for number, _, a, b in top:
        found = set()
        for m in re.finditer(r'(?<![\w.>])([A-Za-z_]\w*)\b(\s*[(<])?', '\n'.join(lines[a:b])):
            for names in ((calls,) if m.group(2) else ()) + (others,):
                owners = names.get(m.group(1), ())
                if number not in owners:
                    found |= {n for n in owners if 0 < n < number}
        uses[number] = sorted(found)
    return uses


def host_functions(names):
    """{name: sorted 'layer/module.py::Class.function'} of the host functions that hold `name` as a string constant
    outside their docstring. Tests are not host code."""
    found = {n: set() for n in names}
    for path in sorted(paths.PKG.rglob('*.py')):
        rel = path.relative_to(paths.PKG).as_posix()
        if rel.startswith('tests/'):
            continue

        def walk(node, prefix):
            for child in ast.iter_child_nodes(node):
                if isinstance(child, ast.ClassDef):
                    walk(child, prefix + [child.name])
                elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    doc = ast.get_docstring(child, clean=False)
                    held = {
                        c.value for c in ast.walk(child) if isinstance(c, ast.Constant) and isinstance(c.value, str)
                    }
                    held.discard(doc)
                    for n in held & found.keys():
                        found[n].add(f'{rel}::{".".join(prefix + [child.name])}')
                    walk(child, prefix + [child.name])

        walk(ast.parse(path.read_text(encoding='utf-8')), [])
    return {n: sorted(v) for n, v in found.items()}


def literal_setters():
    """{symbol: {pointer}} for every place in the host folders where a string constant spells the symbol out as a -D
    option or a #define line. The pointer is 'path::Class.function' of the innermost function, or the path alone for
    module code. Docstrings are not read. A name built at run time is not a literal and cannot be found this way: a
    flag handed on from a list, or an f-string piece that stops inside the name (a prefix joined to a value)."""
    out = {}
    scopes = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
    pattern = re.compile(r'(?:-D|#\s*define\s+)([A-Za-z_]\w*)')
    for folder in HOST_FOLDERS:
        for path in sorted((paths.PKG / folder).rglob('*.py')):
            rel = path.relative_to(paths.PKG).as_posix()
            tree = ast.parse(path.read_text(encoding='utf-8'))
            docs = {ast.get_docstring(n, clean=False) for n in ast.walk(tree) if isinstance(n, scopes)}

            def record(value, qual, open_end=False):
                for m in pattern.finditer(value):
                    cut_short = open_end and m.end() == len(value)
                    if not cut_short and (rel, m.group(1)) not in OTHER_PROGRAMS:
                        out.setdefault(m.group(1), set()).add(rel + ('::' + '.'.join(qual) if qual else ''))

            def walk(node, qual):
                for child in ast.iter_child_nodes(node):
                    if isinstance(child, scopes):
                        walk(child, qual + [child.name])
                    elif isinstance(child, ast.JoinedStr):
                        for k, piece in enumerate(child.values):
                            if isinstance(piece, ast.Constant) and isinstance(piece.value, str):
                                record(piece.value, qual, open_end=k + 1 < len(child.values))
                            else:
                                walk(piece, qual)
                    elif isinstance(child, ast.Constant) and isinstance(child.value, str) and child.value not in docs:
                        record(child.value, qual)
                    else:
                        walk(child, qual)

            walk(tree, [])
    return out


def flag_lists(name):
    """Where backends/flags.py lists a flag name, as guide text; '' for a name it does not list."""
    found = []
    if name in flags.KERNEL_FLAGS:
        found.append('`backends/flags.py::KERNEL_FLAGS`')
    variants = [v for v, names in flags.KSPLIT_VARIANTS.items() if name in names]
    if variants:
        found.append('`backends/flags.py::KSPLIT_VARIANTS` (' + ', '.join(variants) + ')')
    if name in flags.resolve_config((), role='lut').flags:
        found.append('`backends/flags.py::resolve_config` (role lut)')
    if name.startswith('SOSFUSE2_') and name[9:] in flags.STAGE1_FLAGS and name[9:] != 'FMAD':
        found.append('`backends/flags.py::STAGE1_FLAGS`')
    return 'flag list: ' + '; '.join(found) if found else ''


def symbol_rows(text=None):
    """[[symbol, set by, default in the file, sections]] of the compile symbol table of the guide, as cell texts."""
    uses, _, defaults = symbol_inputs(text)
    literal = literal_setters()
    rows = []
    for name, used in uses.items():
        setters = [', '.join(f'`{p}`' for p in sorted(literal.get(name, ()))), flag_lists(name)]
        rows.append(
            [
                f'`{name}`',
                '; '.join(c for c in setters if c) or 'no host code',
                f'`{defaults[name]}`' if name in defaults else 'none',
                ' '.join(map(str, used)) or 'none',
            ]
        )
    return rows


def comment_block(first, rest=(), indent='', hang=''):
    """Comment lines: a wrapped first paragraph, then wrapped items indented by two more spaces."""
    out = textwrap.wrap(first, WIDTH - 3, initial_indent=indent, subsequent_indent=indent + hang)
    for item in rest:
        out += textwrap.wrap(
            item,
            WIDTH - 3,
            initial_indent=indent + '  ',
            subsequent_indent=indent + '    ',
            break_long_words=False,
            break_on_hyphens=False,
        )
    return ['//' + (' ' + line if line else '') for line in out]


def facts(text=None):
    """Sections, indented markers, and entry points with their section, the sections it uses and host functions."""
    text = kernel_text() if text is None else text
    top, inner = sections(text)
    rows = entry_points(text)
    uses = section_uses(text, top)
    hosts = host_functions([r['name'] for r in rows])
    for r in rows:
        r['section'] = section_of(top, r['line'])
        r['uses'] = uses.get(r['section'], [])
        r['hosts'] = hosts[r['name']]
    return top, inner, rows


def expected_map(text=None):
    top, inner, rows = facts(text)
    out = comment_block(MAP_HEAD) + ['//']
    for number, name, _, _ in top:
        own = [r['name'] for r in rows if r['section'] == number]
        out += comment_block(f'{number:2d} {name}' + (': ' + ', '.join(own) if own else ''), hang='     ')
        marks = [title for n, title, _ in inner if n == number]
        for k, title in enumerate(marks, 1):
            out += comment_block(f'{number}.{k} {title}', indent='     ')
    return out + ['']


def expected_entry_comment(row):
    return comment_block(
        f'Entry point {row["name"]}, section {row["section"]}.',
        [
            'Compiled when: ' + '; '.join(row['guards']),
            'Its section uses names of sections: ' + ' '.join(map(str, row['uses'])),
        ],
    )


def entry_rows(text=None):
    """[[entry point, section, sections used, host functions]] of the entry point table of the guide, as cell texts.
    The fifth column of that table, the tests that name the entry point, is chosen by hand."""
    return [
        [
            f'`{r["name"]}`',
            str(r['section']),
            ' '.join(map(str, r['uses'])),
            ', '.join(f'`{p}`' for p in r['hosts']),
        ]
        for r in facts(text)[2]
    ]


def comment_above(lines, index):
    """The run of whole-line comments that ends right above lines[index], cut at its last 'Entry point' line."""
    start = index
    while start > 0 and lines[start - 1].startswith('//'):
        start -= 1
    block = lines[start:index]
    begins = [k for k, line in enumerate(block) if line.startswith('// Entry point ')]
    return block[begins[-1] :] if begins else []


def symbol_inputs(text=None):
    """(uses, flagged, defaults) of the compile symbols that come from outside the file: symbols a directive reads that
    the file never defines, symbols the file defines only as a default inside their own #ifndef block, the flag names
    of backends/flags.py and the symbols host code spells out (literal_setters). `uses` is {symbol: sorted section
    numbers whose code names it}, `flagged` the flag names, `defaults` {symbol: default text in the file}."""
    text = kernel_text() if text is None else text
    top, _ = sections(text)
    code = code_only(text)
    read, defined, values, open_blocks = set(), {}, {}, []
    for line in re.sub(r'\\\n', ' ', code).split('\n'):
        m = re.match(r'\s*#\s*(if|ifdef|ifndef|elif|else|endif|define)\b\s*(\w*)(.*)$', line)
        if not m:
            continue
        kind, word, rest = m.groups()
        if kind in ('if', 'ifdef', 'ifndef', 'elif'):
            read |= set(re.findall(r'[A-Za-z_]\w*', word + rest)) - {'defined'}
        if kind in ('if', 'ifdef', 'ifndef'):
            open_blocks.append(word if kind == 'ifndef' else None)
        elif kind in ('elif', 'else'):
            open_blocks[-1] = None
        elif kind == 'endif':
            open_blocks.pop()
        else:
            defined.setdefault(word, []).append(word in open_blocks)
            values[word] = ' '.join(rest.split())
    defaults = {n: values[n] for n, guarded in defined.items() if all(guarded)}
    flagged = set(flags.KERNEL_FLAGS) | {f for v in flags.KSPLIT_VARIANTS.values() for f in v}
    flagged |= set(flags.resolve_config((), role='lut').flags)
    flagged |= {'SOSFUSE2_' + f for f in flags.STAGE1_FLAGS if f != 'FMAD'}
    symbols = (read - defined.keys()) | defaults.keys() | flagged | literal_setters().keys()
    lines = code.split('\n')
    uses = {
        s: sorted({section_of(top, i) for i, line in enumerate(lines) if re.search(r'\b%s\b' % re.escape(s), line)})
        for s in sorted(symbols)
    }
    return uses, flagged, defaults


def symbol_facts(text=None):
    """{symbol: sorted section numbers whose code names it}; see symbol_inputs."""
    return symbol_inputs(text)[0]


def table(document, heading):
    """Rows (lists of cell texts) of the first table under `heading` in a Markdown document."""
    part = document.split(heading + '\n', 1)[1].split('\n## ', 1)[0]
    rows = [[c.strip() for c in ln.strip().strip('|').split('|')] for ln in part.splitlines() if ln.startswith('|')]
    return rows[2:]


def guide_text():
    if not (ROOT / 'pyproject.toml').is_file():
        pytest.skip('docs/KERNEL.md is at the root of a source checkout, not in the installed package')
    assert GUIDE.is_file(), 'docs/KERNEL.md is missing from this source checkout'
    return GUIDE.read_text(encoding='utf-8')


def pointer_exists(pointer):
    from sosfuse2.tests.test_docs_pointers import defined, locate

    name, _, member = pointer.partition('::')
    found = locate(name)
    return found is not None and (not member or defined(found, member))


def test_kernel_parts_and_compiler_lines():
    parts = dependencies.CUDA_PARTS
    assert set(parts) == {p.relative_to(paths.PKG).as_posix() for p in (paths.PKG / 'backends/kernel').glob('*.cu')}
    assert len(parts) == len(set(parts)) and set(parts) <= dependencies.FILES.keys()
    line = 1
    for part in parts:
        lines = (paths.PKG / part).read_text(encoding='utf-8').splitlines(keepends=True)
        # Parse each part separately so a conditional cannot close in another file.
        entry_points(''.join(lines))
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


def test_map_and_entry_comments_match_the_code():
    text = kernel_text()
    lines = text.split('\n')
    top, inner, rows = facts(text)
    names = [name for _, name, _, _ in top]
    assert len(set(names)) == len(names) and top[0][2] > 0, 'section names are unique and the map comes first'
    assert all(top[0][2] <= i for _, _, i in inner) and len({(n, t) for n, t, _ in inner}) == len(inner)
    hint = 'print the expected comments with: python -m sosfuse2.tests.test_kernel_guide'
    assert lines[: top[0][2]] == expected_map(text), 'the map at the top of kernel.cu differs from the code; ' + hint
    wrong = [r['name'] for r in rows if comment_above(lines, r['line']) != expected_entry_comment(r)]
    assert not wrong, f'entry point comments differ from the code: {wrong}; ' + hint


def test_every_entry_point_is_named_by_host_code():
    _, _, rows = facts()
    names = [r['name'] for r in rows]
    assert names and len(names) == len(set(names)), names
    unnamed = [r['name'] for r in rows if not r['hosts']]
    assert not unnamed, f'no host function names these entry points: {unnamed}'
    assert all(pointer_exists(p) for r in rows for p in r['hosts'])
    # Scope: the names above are string constants in those functions. Whether each call asks the compiler for the
    # right name is host behaviour and is not checked here.


def test_guide_lists_the_sections_and_entry_points():
    document = guide_text()
    text = kernel_text()
    top, inner, rows = facts(text)
    listed = table(document, '## Sections')
    expected = [[str(number), name] for number, name, _, _ in top]
    assert [row[:2] for row in listed] == expected, 'docs/KERNEL.md, Sections: numbers and names follow kernel.cu'
    for row, (_, _, start, _) in zip(listed, top, strict=True):
        part, _ = kernel_location(start + 1)
        assert row[3] == f'`{part.removeprefix("backends/kernel/")}`'
    code = code_only(text).split('\n')

    def occurs(name, number):
        _, _, a, b = top[number - 1]
        return any(re.search(r'\b%s\b' % re.escape(name), line) for line in code[a:b])

    strays = [(row[0], n) for row in listed for n in re.findall(r'`(\w+)`', row[2]) if not occurs(n, int(row[0]))]
    assert not strays, f'docs/KERNEL.md, Sections: names that do not occur in the code of the section: {strays}'
    marks = {}
    for number, title, _ in inner:
        marks.setdefault(number, []).append(title)
    parts = document.split('Parts of the `Transport` struct', 1)[1].split('\n## ', 1)[0]
    number = next(n for n, name, _, _ in top if name == 'Fused transport')
    assert re.findall(r'"([^"]+)"', parts) == marks[number], 'the Transport parts follow the indented markers'
    strays = [n for n in re.findall(r'`(\w+)`', parts) if not occurs(n, number)]
    assert not strays, f'docs/KERNEL.md, Transport parts: names that do not occur in the section: {strays}'
    # Every declared method has an out-of-class definition, including all sample_view overloads.
    declaration = '\n'.join(code[top[number - 1][2]:top[number - 1][3]]).split('struct Transport :', 1)[1]
    methods = re.findall(r'__device__[^;{(]*?\b(\w+)\s*\(', declaration)
    definitions = re.findall(r'Transport<Record>::(\w+)\s*\(', '\n'.join(code))
    assert methods and sorted(methods) == sorted(definitions)
    listed = table(document, '## Entry points')
    assert [row[0].strip('`') for row in listed] == [r['name'] for r in rows], (
        'docs/KERNEL.md, Entry points: one row for each entry point, in file order'
    )
    problems = []
    for r, row in zip(rows, listed):
        _, section, uses, hosts, tests = row[:5]
        if section != str(r['section']) or uses != ' '.join(map(str, r['uses'])):
            problems.append(f'{r["name"]}: section {r["section"]}, uses {r["uses"]}')
        named = re.findall(r'`([^`]+)`', hosts)
        if not named or named != r['hosts'] or not all(pointer_exists(p) for p in named):
            problems.append(f'{r["name"]}: host functions must be exactly {r["hosts"]}')
        for name in re.findall(r'`(tests/[^`]+)`', tests):
            path = paths.PKG / name
            if not path.is_file() or not re.search(r'\b%s\b' % r['name'], path.read_text(encoding='utf-8')):
                problems.append(f'{r["name"]}: {name} does not exist or does not name the entry point')
    assert not problems, f'{problems}; print the first four columns with: python -m sosfuse2.tests.test_kernel_guide'


def test_guide_lists_every_compile_symbol():
    document = guide_text()
    listed = [row[:4] for row in table(document, '## Compile symbols')]
    expected = symbol_rows()
    names = [row[0] for row in listed]
    assert len(names) == len(set(names)), f'docs/KERNEL.md, Compile symbols: a symbol has two rows: {names}'
    wrong = [e[0] for e in expected if e not in listed] + [row[0] for row in listed if row not in expected]
    assert not wrong, (
        f'docs/KERNEL.md, Compile symbols: rows that differ from the code or are missing: {sorted(set(wrong))}; '
        'print the table with: python -m sosfuse2.tests.test_kernel_guide'
    )


if __name__ == '__main__':
    kernel = kernel_text()
    print('\n'.join(expected_map(kernel)))
    for entry in facts(kernel)[2]:
        print('\n'.join(['', *expected_entry_comment(entry)]))

    print('\n| Entry point | Section | Uses sections | Host functions |\n|---|---|---|---|')
    for cells in entry_rows(kernel):
        print('| ' + ' | '.join(cells) + ' |')

    print('\n| Symbol | Set by | Default in the file | Sections |\n|---|---|---|---|')
    for cells in symbol_rows(kernel):
        print('| ' + ' | '.join(cells) + ' |')
