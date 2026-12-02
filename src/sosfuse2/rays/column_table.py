"""Compatibility name for the profile column tables, including their shared in-memory cache."""

import sys
from ..atmosphere import slant_columns

sys.modules[__name__] = slant_columns
