"""Materialize settings and signed input identities."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from common import (
    add_paths, configure_root, dump, package_identity, read, require_legacy_top, require_observer, sha, work_path,
)


def main():
    parser = argparse.ArgumentParser()
    add_paths(parser, arms=True)
    parser.add_argument('--arm', required=True)
    parser.add_argument('--status')
    parser.add_argument('--reason', default='')
    args = parser.parse_args()
    work = work_path(args.work)
    configure_root(work)
    arms = read(args.arms_file)
    if args.arm not in ('A0', 'A1', 'A2') or args.arm not in arms:
        raise ValueError('E_UNKNOWN_ARM')
    dest = work / 'engine' / args.arm
    if args.status:
        dump(dest / 'progress.json', dict(engine_config_id=args.arm, status=args.status, reason=args.reason))
        return
    from sosfuse2.foundation import paths
    from sosfuse2.jobs import run_state as engine

    c = read(args.config)
    settings = dict(c['settings'], **arms[args.arm])
    if settings.get('anderson_tol', engine.ANDERSON_TOLERANCE) != 0.001:
        raise ValueError('E_TOLERANCE')
    require_legacy_top(settings)
    require_observer(settings)
    with TemporaryDirectory() as scratch:  # the stored settings.json changes only after the record has been compared
        resolved = Path(scratch) / 'settings.json'
        dump(resolved, settings)
        cfg = engine.settings_for(SimpleNamespace(reduced=False, settings_json=resolved))
    require_observer(cfg)
    if cfg.get('kernel', {}).get('ground_sh', {}).get('order') != 24:
        raise ValueError('E_GROUND_SH')
    if engine.ANDERSON_TOLERANCE != 0.001:
        raise ValueError('E_TOLERANCE')
    identity = package_identity()
    record = dict(
        engine_config_id=args.arm,
        overrides=arms[args.arm],
        settings=cfg,
        tolerance=0.001,
        engine_version=identity['version'],
        engine_commit=identity['commit'],
        states_sha256=sha(work / 'states.json'),
        states_parent_sha256=sha(paths.ASSETS / 'states_v2.json'),
        optics_sha256=sha(work / 'out/optics.json'),
    )
    path = dest / 'record.json'
    if path.exists() and read(path) != record:
        raise ValueError('E_ARM_RESUME_SHA ' + args.arm)
    dump(dest / 'settings.json', settings)
    dump(path, record)


if __name__ == '__main__':
    main()
