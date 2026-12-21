"""Scalar stratospheric inputs shared by the solver and queue preflight.

Do not import NumPy here. A queue can group columns before it selects
a device or sets the thread limits for numerical libraries.
"""

import math

from ..foundation.top import NORMALIZATION_TOP_KM


def tau_of(state, *, force_on=False):
    """Optical depth at 550 nm. Disabled layers never consult their parameters."""
    layer = state.get('stratosphere', {})
    if not force_on and (not isinstance(layer, dict) or layer.get('status') != 'enabled'):
        return 0.0
    if not isinstance(layer, dict):
        raise ValueError('E_STRATO_PROFILE')
    try:
        tau = float(state.get('parameters', state).get('stratosphere_tau550', 0.0))
    except (AttributeError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError('E_STRATO_TAU: invalid scalar') from exc
    if not math.isfinite(tau) or tau < 0:
        raise ValueError('E_STRATO_TAU: finite nonnegative required')
    return tau


def profile_parameters(state):
    """Return the Gaussian center and width in km, before numerical normalization."""
    cfg = state.get('stratosphere', {})
    if not isinstance(cfg, dict) or cfg.get('profile', 'gaussian') != 'gaussian':
        raise ValueError('E_STRATO_PROFILE')
    try:
        center = float(cfg.get('center_km', 21.0))
        sigma = float(cfg.get('sigma_km', 3.0))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('E_STRATO_PROFILE_PARAMETERS') from exc
    if not math.isfinite(center) or not math.isfinite(sigma):
        raise ValueError('E_STRATO_PROFILE_PARAMETERS')
    if sigma < 1 or not 0 <= center <= NORMALIZATION_TOP_KM:
        raise ValueError('E_STRATO_PROFILE_UNSUPPORTED')
    return center, sigma
