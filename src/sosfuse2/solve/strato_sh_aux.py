"""FP32 stratosphere sidecar and legacy reference-run metadata selector."""

import os
import numpy as np
from ..backends.sh_layout import count, pack_planes


def strato_sh_aux(src, xp=np, pair=False, L=32):
    """Append STRATO SH to the private SH sidecar (FP32).

    plane 0: src[:,10:10+K,:]; plane 1: src[:,10+K:10+2*K,:] (K = count(L)).
    The complete plane 0 retains its original layout, not a per-cell interleave.
    Kernel source-cell count nh*nc must equal src.shape[0] (wrapper checks this).
    """
    K = count(L)
    if src.ndim != 3 or src.shape[1] != 10 + 2 * K or src.dtype != np.dtype('f4'):
        raise ValueError(f'E_STRATO_SH_SOURCE: FP32 [cell,{10 + 2 * K},W] required')
    if src.shape[2] not in (1, 15):
        raise ValueError('E_STRATO_SH_WAVES: W must be 1 or 15')
    planes = src[:, 10 : 10 + K], src[:, 10 + K :]
    return pack_planes(planes, L, xp, paired=pair)


def _async_enabled(kernel):
    """Used only in legacy reference-run metadata; the removed round executor no longer consumes this.

    SOSFUSE2_STRATO_ASYNC '1'/'0' wins; unset = device profile strato_async (cuda only)."""
    text = os.environ.get('SOSFUSE2_STRATO_ASYNC', '').strip()
    if text not in ('', '0', '1'):
        raise ValueError('E_STRATO_CONTROL: invalid SOSFUSE2_STRATO_ASYNC (0 or 1)')
    if text:
        return text == '1'
    profile = kernel.device()[1] if hasattr(kernel, 'device') else {}
    return bool(profile.get('strato_async'))
