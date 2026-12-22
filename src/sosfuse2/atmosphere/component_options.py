"""Molecular column order, reference mode and state parameters."""

from contextlib import contextmanager
from contextvars import ContextVar
import math

MOLECULAR_COLUMNS = (0, 2, 3, 4)
_REFERENCE = ContextVar('sosfuse2_s1_reference', default=False)


@contextmanager
def _s1_reference():
    """Private in-process test or reference fixture; never a production environment switch."""
    token = _REFERENCE.set(True)
    try:
        yield
    finally:
        _REFERENCE.reset(token)


def reference_active():
    return _REFERENCE.get()


def no2_du(state):
    value = state.get('parameters', {}).get('no2_du', 0.207)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError('E_NO2_DU: finite non-negative no2_du required')
    return float(value)


def o4_enabled(state):
    value = state.get('parameters', {}).get('o4', True)
    if type(value) is not bool:
        raise ValueError('E_O4_SWITCH: o4 must be a bool')
    return value
