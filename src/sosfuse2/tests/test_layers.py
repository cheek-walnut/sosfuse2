"""Check imports between the eleven package layers, including imports nested in functions and classes."""

import ast
import importlib

from sosfuse2.foundation import paths

LAYERS = (
    'foundation', 'atmosphere', 'rays', 'precompute', 'backends', 'solve', 'outputs', 'nightsky', 'jobs', 'checks',
    'asset_tools',
)

def modules(root):
    """Dotted name -> source path of every module outside tests/."""
    found = {}
    for path in sorted(root.rglob('*.py')):
        parts = ('sosfuse2', *path.relative_to(root).with_suffix('').parts)
        if parts[1] == 'tests':
            continue
        found['.'.join(parts[:-1] if parts[-1] == '__init__' else parts)] = path
    return found


def layer(module):
    parts = module.split('.')
    return LAYERS.index(parts[1]) if len(parts) > 1 and parts[1] in LAYERS else len(LAYERS)


def targets(node, package, found):
    """Modules named by one import; unresolved names imported from a package are reported as missing modules."""
    if isinstance(node, ast.Import):
        names = [alias.name for alias in node.names]
    elif isinstance(node, ast.ImportFrom):
        base = node.module or ''
        if node.level:
            parts = package.split('.')
            base = '.'.join(parts[: len(parts) - node.level + 1] + ([node.module] if node.module else []))
        names = []
        is_package = base in found and found[base].name == '__init__.py'
        exports = vars(importlib.import_module(base)) if is_package else {}
        for alias in node.names:
            name = f'{base}.{alias.name}'
            if name in found or (is_package and alias.name != '*' and alias.name not in exports):
                names.append(name)
            else:
                names.append(base)
    else:
        return []
    return sorted({name for name in names if name.split('.')[0] == 'sosfuse2'})


def imports(root):
    """(importer, imported, function, line) per import statement; function is '' outside any function (a class body
    runs when the module is imported, so it counts as module level)."""
    found = modules(root)
    result = []

    def visit(module, package, node, scope, in_function):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                nested = in_function or not isinstance(child, ast.ClassDef)
                visit(module, package, child, (*scope, child.name), nested)
                continue
            for target in targets(child, package, found):
                result.append((module, target, '.'.join(scope) if in_function else '', child.lineno))
            visit(module, package, child, scope, in_function)

    for module, path in found.items():
        package = module if path.name == '__init__.py' else module.rpartition('.')[0]
        visit(module, package, ast.parse(path.read_bytes(), str(path)), (), False)
    return found, result


def upward(root):
    found, result = imports(root)
    return found, [row for row in result if layer(row[0]) < layer(row[1])]


def where(found, root, rows):
    return [f'{found[a].relative_to(root)}:{line} {a} -> {b} in {f or "<module level>"}' for a, b, f, line in rows]


def test_layer_folders_are_the_packages():
    packages = {path.parent.name for path in paths.PKG.glob('*/__init__.py')} - {'tests'}
    assert packages == set(LAYERS)


def test_imported_modules_and_package_names_exist():
    found, result = imports(paths.PKG)
    missing = [row for row in result if row[1] not in found]
    assert not missing, where(found, paths.PKG, missing)


def test_solver_reexport():
    from sosfuse2.solve import source_iteration, source_solver

    assert source_solver.Solver is source_iteration.Solver
    assert source_iteration.Solver.__module__ == 'sosfuse2.solve.source_iteration'


def test_source_iteration_does_not_import_source_solver():
    found, rows = imports(paths.PKG)
    edge = ('sosfuse2.solve.source_iteration', 'sosfuse2.solve.source_solver')
    reverse = [row for row in rows if row[:2] == edge]
    assert not reverse, where(found, paths.PKG, reverse)


def test_import_graph_has_no_upward_edges():
    found, rows = upward(paths.PKG)
    assert not rows, where(found, paths.PKG, rows)


def cycles(rows):
    """Groups of modules that import each other, directly or through others; function-local imports count."""
    graph = {}
    for a, b, _, _ in rows:
        if a != b:
            graph.setdefault(a, set()).add(b)

    def reach(start):
        seen, stack = set(), [start]
        while stack:
            for name in graph.get(stack.pop(), ()):
                if name not in seen:
                    seen.add(name)
                    stack.append(name)
        return seen

    reached = {name: reach(name) for name in graph}
    return sorted({tuple(sorted(b for b in reached[a] if a in reached.get(b, ()))) for a in graph if a in reached[a]})


def test_import_graph_has_no_cycles():
    _, rows = imports(paths.PKG)
    assert cycles(rows) == []
    assert cycles([('a', 'b', '', 1), ('b', 'c', 'f', 1), ('c', 'a', '', 1), ('c', 'd', '', 1)]) == [('a', 'b', 'c')]


def test_nothing_imports_the_night_sky_package():
    """nightsky is a post-processing step: no solver, table or job module depends on it."""
    users = [name for name, path in modules(paths.PKG).items()
             if not name.startswith('sosfuse2.nightsky') and 'nightsky' in path.read_text(encoding='utf-8')]
    assert users in ([], ['sosfuse2.foundation.dependencies'])  # the file registry names its three files


def test_import_graph_finds_nested_and_package_imports(tmp_path):
    for layer_name in ('jobs', 'solve'):
        folder = tmp_path / layer_name
        folder.mkdir()
        (folder / '__init__.py').touch()
    (tmp_path / 'solve' / 'example.py').write_text(
        'def nested():\n    from ..jobs import run_state\n'
        'class Example:\n    import sosfuse2.jobs.run_state\n'
    )
    (tmp_path / 'jobs' / 'run_state.py').touch()
    _, rows = upward(tmp_path)
    assert rows == [
        ('sosfuse2.solve.example', 'sosfuse2.jobs.run_state', 'nested', 2),
        ('sosfuse2.solve.example', 'sosfuse2.jobs.run_state', '', 4),
    ]


def test_legacy_column_table_and_input_reader_share_their_implementations():
    from sosfuse2.asset_tools import iprt as legacy_iprt
    from sosfuse2.atmosphere import iprt, slant_columns
    from sosfuse2.rays import column_table

    assert column_table is slant_columns
    assert legacy_iprt is iprt


def test_transport_stages_only_use_kernel_context():
    root = paths.PKG / 'solve'
    tree = ast.parse((root / 'kernel_context.py').read_bytes())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'KernelContext')
    names = {n.name for n in cls.body if isinstance(n, ast.FunctionDef)} | {'__dict__'}
    names.update(n.target.id for n in cls.body if isinstance(n, ast.AnnAssign))
    names.update(n.attr for n in ast.walk(cls) if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store)
                 and isinstance(n.value, ast.Name) and n.value.id == 'self')
    stages = ('bundle_columns', 'transport_arguments', 'transport_constants', 'transport_launch',
              'refracted_transport', 'ksplit', 'ksplit_budget', 'ksplit_execution', 'ray_launch', 'fast_transport')
    for stage in stages:
        for node in ast.walk(ast.parse((root / f'{stage}.py').read_bytes())):
            if isinstance(node, ast.Attribute) and ast.unparse(node.value).split('.')[-1] == 'context':
                assert node.attr in names, f'{stage}:{node.lineno} {node.attr}'
