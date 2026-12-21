"""Check the source distribution and its test dependencies."""

import fnmatch

import pytest

from sosfuse2.foundation import paths

ROOT = paths.PKG.parent.parent


def test_sdist_carries_tools_and_the_test_extra_needs_pytest_9():
    if not (ROOT / 'pyproject.toml').is_file():
        pytest.skip('Packaging configuration is only available in a source checkout')
    tomllib = pytest.importorskip('tomllib')
    config = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))
    assert 'tools' in config['tool']['hatch']['build']['targets']['sdist']['only-include']
    # only-include lets tools/ in; the build-wide exclude patterns must not take its files out again. A pattern
    # excludes a file when it matches the path, a folder above it, or (after a leading **/) either at any depth.
    patterns = config['tool']['hatch']['build'].get('exclude', [])

    def excluded(parts):
        for pattern in patterns:
            anywhere = pattern.startswith('**/') or '/' not in pattern.strip('/')
            body = pattern.removeprefix('**/').strip('/')
            for end in range(1, len(parts) + 1):
                for start in range(end) if anywhere else (0,):
                    if fnmatch.fnmatchcase('/'.join(parts[start:end]), body):
                        return pattern
        return None

    assert excluded(('tools', 'gf', '__pycache__', 'reference.pyc')) == '**/__pycache__'  # the matcher finds a cache
    shipped = [
        p.relative_to(ROOT).parts
        for p in (ROOT / 'tools').rglob('*')
        if p.is_file() and p.suffix in ('.py', '.md', '.json') and '__pycache__' not in p.parts
    ]
    assert shipped and not {excluded(parts) for parts in shipped} - {None}
    assert config['project']['optional-dependencies']['test'] == ['pytest>=9']
