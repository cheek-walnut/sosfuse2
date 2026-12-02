#!/usr/bin/env python3
"""US1976 hydrostatics + IPRT ozone-shape asset, deterministically generated from the IPRT phase-E inputs."""

import argparse
from ..atmosphere.usstd76 import CONTEXT as CONTEXT, PRECISION as PRECISION, build as build, iprt as iprt, text
from ..foundation import paths


if __name__ == '__main__':
    from pathlib import Path

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('out', nargs='?', type=Path, help='output JSON (default: the work-root asset location)')
    out = ap.parse_args().out or paths.work_root() / 'assets' / 'usstd76_profile.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text())
    print(out)
