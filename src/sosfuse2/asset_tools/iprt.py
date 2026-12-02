"""Compatibility name for the IPRT input reader and its download settings."""

import sys
from ..atmosphere import iprt

sys.modules[__name__] = iprt
