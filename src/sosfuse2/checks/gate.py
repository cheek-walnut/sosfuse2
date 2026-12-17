"""Compatibility name for the numerical reference checks."""

import sys

from . import reference_checks

if __name__ == '__main__':
    print('Use python -m sosfuse2 reference_checks instead.', file=sys.stderr)
    raise SystemExit(reference_checks.main())

sys.modules[__name__] = reference_checks
