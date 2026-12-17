"""Assemble or verify the fixed 1.10.6 full-grid reference for the 1.17.0 checker."""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
from sosfuse2.checks import reference_checks

HERE = Path(__file__).resolve().parent
REFERENCE = 'gf_L19s3_tau0p01_aod0p4_g0p65_e2620f6f90c39dcb.npz'
NPZ = {'bytes': 81003052, 'sha256': '4a0f538d5fc58d192303b51e9437c3399362f2da3d2cb8df69a593eb661861b5'}
SUPPORT = ('README.md', 'rig/bake/bake_run.py')


def record(path):
    with path.open('rb') as stream:
        return {'bytes': path.stat().st_size, 'sha256': hashlib.file_digest(stream, 'sha256').hexdigest()}


def inventory():
    return {**{name: record(HERE / name) for name in SUPPORT}, REFERENCE: NPZ}


def verify(root):
    expected = inventory()
    allowed = set(expected) | {'manifest.json'}
    paths = list(root.rglob('*'))
    if any(p.is_symlink() for p in paths) or {p.relative_to(root).as_posix() for p in paths if not p.is_dir()} != allowed:
        raise ValueError('E_BUNDLE_CONTENTS')
    manifest = json.loads((root / 'manifest.json').read_text())
    if manifest != expected:
        raise ValueError('E_BUNDLE_MANIFEST')
    for name, wanted in expected.items():
        if record(root / name) != wanted:
            raise ValueError(f'E_BUNDLE_FILE: {name}')
    with np.load(root / REFERENCE, allow_pickle=False) as table:
        actual = reference_checks.sha(table['radiance'])
        if actual != reference_checks.manifest()['gf']['radiance_sha256']:
            raise ValueError('E_BUNDLE_RADIANCE')
    print(f'{REFERENCE} {NPZ["bytes"]} bytes; radiance_sha256={actual}')


def create(reference, destination):
    if destination.exists():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(dir=destination.parent) as scratch:
        staging = Path(scratch) / 'bundle'
        staging.mkdir()
        for name in SUPPORT:
            (staging / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(HERE / name, staging / name)
        shutil.copyfile(reference, staging / REFERENCE)
        (staging / 'manifest.json').write_text(json.dumps(inventory(), indent=2, sort_keys=True) + '\n')
        verify(staging)
        staging.rename(destination)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest='command', required=True)
    make = cmds.add_parser('create')
    make.add_argument('reference', type=Path)
    make.add_argument('destination', type=Path)
    cmds.add_parser('verify').add_argument('destination', type=Path)
    args = parser.parse_args()
    if args.command == 'create':
        create(args.reference, args.destination)
    else:
        verify(args.destination)
