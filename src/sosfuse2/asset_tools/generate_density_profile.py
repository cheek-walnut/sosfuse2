#!/usr/bin/env python3
"""US1976 hydrostatics + IPRT ozone-shape asset, deterministically generated from the IPRT phase-E inputs."""

import argparse
import hashlib
import os
from pathlib import Path
import tempfile

from ..atmosphere import density
from ..atmosphere.usstd76 import CONTEXT as CONTEXT, PRECISION as PRECISION, build as build, iprt as iprt, text
from ..foundation import paths


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__ and __doc__.splitlines()[0])
    ap.add_argument('out', nargs='?', type=Path, help='output JSON (default: the work-root asset location)')
    out = ap.parse_args(argv).out or paths.work_root() / 'assets' / 'usstd76_profile.json'
    payload = text()
    digest = hashlib.sha256(payload.encode()).hexdigest()
    if digest != density.ASSET_SHA256:
        raise RuntimeError(
            f'E_DENSITY_ASSET_SHA256: regenerated usstd76_profile.json is {digest}, expected {density.ASSET_SHA256}'
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=out.name + '.', suffix='.tmp', dir=out.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as handle:
            handle.write(payload)
        os.replace(tmp, out)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    print(out)


if __name__ == '__main__':
    main()
