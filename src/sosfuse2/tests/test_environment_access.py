"""The functions that touch os.environ. New code takes settings as arguments, so the list only shrinks."""

import ast
from pathlib import Path

from sosfuse2.foundation import paths

LIST = Path(__file__).with_name('environment_access.txt')
NAMES = {'environ', 'environb', 'getenv', 'getenvb', 'putenv', 'unsetenv'}


def accesses(source):
    """Names of the functions that use os.environ or os.getenv, and '(module)' for code outside a function."""
    found = set()

    def visit(node, scope):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            scope = f'{scope}.{node.name}' if scope else node.name
        used = isinstance(node, ast.Attribute) and node.attr in NAMES
        imported = isinstance(node, ast.ImportFrom) and node.module == 'os' and NAMES & {a.name for a in node.names}
        if used or imported:
            found.add(scope or '(module)')
        for child in ast.iter_child_nodes(node):
            visit(child, scope)

    visit(ast.parse(source), '')
    return found


def test_environment_access_only_shrinks():
    found = {
        f'{path.relative_to(paths.PKG).as_posix()} {name}'
        for path in paths.PKG.rglob('*.py') if 'tests' not in path.relative_to(paths.PKG).parts
        for name in accesses(path.read_text(encoding='utf-8'))
    }
    listed = set(LIST.read_text(encoding='utf-8').splitlines())
    assert not found - listed, 'Pass the value as an argument instead of reading os.environ here.'
    assert not listed - found, f'No longer needed. Remove these lines from {LIST.name}.'


def test_every_form_is_found():
    assert accesses('import os as o\ndef f(): return o.environ["A"]') == {'f'}
    assert accesses('from os import getenv\nclass C:\n    def g(self): import os; os.getenv("A")') == {'(module)', 'C.g'}
    assert accesses('def f(environ): return environ["A"]') == set()
