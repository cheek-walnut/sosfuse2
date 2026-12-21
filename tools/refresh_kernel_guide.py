"""Refresh generated comments and tables from the checkout. See docs/KERNEL.md."""

import argparse
from pathlib import Path

from sosfuse2.tests import test_kernel_guide as guide


def comments(text, parts):
    """Apply edits backwards within each file so source line numbers stay valid."""
    top, _, rows = guide.facts(text)
    lines = text.splitlines()
    for (number, _, start, stop), path in zip(top, parts, strict=True):
        begin = 0 if number == 1 else start
        source = lines[begin:stop]
        if path.read_text(encoding='utf-8') != '\n'.join(source) + '\n':
            raise ValueError(f'Expected one section and a final newline in {path.name}')
        for row in reversed(rows):
            if row['section'] == number:
                index = row['line'] - begin
                old = guide.comment_above(source, index)
                source[index - len(old) : index] = guide.expected_entry_comment(row)
        if number == 1:
            if not source[0].startswith('// Map of this file.') or any(
                line and not line.startswith('//') for line in source[:start]
            ):
                raise ValueError('Expected only the generated map before the first section')
            source[:start] = guide.expected_map(text)
        yield path, '\n'.join(source) + '\n'


def replace_table(document, title, rows):
    """Keep headings, prose and table headers unchanged."""
    lines = document.splitlines(keepends=True)
    heading = lines.index(f'## {title}\n')
    start = next(i for i in range(heading, len(lines)) if lines[i].startswith('|')) + 2
    stop = start + len(guide.table(document, f'## {title}'))
    if not all(line.startswith('|') for line in lines[start:stop]):
        raise ValueError(f'Expected a single table under {title}')
    lines[start:stop] = ['| ' + ' | '.join(row) + ' |\n' for row in rows]
    return ''.join(lines)


def tables(text, parts, document):
    """Retain the selected identifiers and test pointers across moves and renumbering."""
    sections = {row[3]: row[2] for row in guide.table(document, '## Sections')}
    tests = {row[0]: row[4] for row in guide.table(document, '## Entry points')}
    rows = []
    for (number, name, _, _), path in zip(guide.sections(text)[0], parts, strict=True):
        key = f'`{path.name}`'
        rows.append([str(number), name, sections.pop(key, ''), key])
    entries = [row + [tests.pop(row[0], 'none')] for row in guide.entry_rows(text)]
    if sections or tests:
        raise ValueError(f'Update the obsolete file or entry names in docs/KERNEL.md first: {[*sections, *tests]}')
    document = replace_table(document, 'Sections', rows)
    document = replace_table(document, 'Entry points', entries)
    return replace_table(document, 'Compile symbols', guide.symbol_rows(text))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true', help='apply changes to the checkout')
    args = parser.parse_args()
    if guide.ROOT.resolve() != Path(__file__).resolve().parents[1]:
        parser.error('Use the package in this checkout (PYTHONPATH=src)')
    parts = [guide.paths.PKG / name for name in guide.dependencies.CUDA_PARTS]
    text = guide.kernel_text()
    files = dict(comments(text, parts))
    files[guide.GUIDE] = tables(text, parts, guide.GUIDE.read_text(encoding='utf-8'))
    changed = False
    for path, result in files.items():
        if path.read_text(encoding='utf-8') != result:
            print(path.relative_to(guide.ROOT))
            changed = True
            if args.write:
                path.write_text(result, encoding='utf-8')
    return int(changed and not args.write)


if __name__ == '__main__':
    raise SystemExit(main())
