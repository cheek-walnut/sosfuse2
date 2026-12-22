"""FP32 stratosphere sidecar."""

import numpy as np
from ..backends.sh_layout import count, pack_planes


def strato_sh_aux(src, xp=np, pair=False, L=32):
    """Append STRATO SH to the private SH sidecar (FP32).

    plane 0: src[:,10:10+K,:]; plane 1: src[:,10+K:10+2*K,:] (K = count(L)).
    The complete plane 0 retains its original layout, not a per-cell interleave.
    Kernel source-cell count nh*nc must equal src.shape[0] (wrapper checks this).
    """
    K = count(L)
    if src.dtype != np.dtype('f4'):
        raise ValueError('E_STRATO_SH_SOURCE: FP32 required')
    planes = src[:, 10 : 10 + K], src[:, 10 + K :]
    return pack_planes(planes, L, xp, paired=pair)
