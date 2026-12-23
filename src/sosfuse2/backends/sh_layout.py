"""SH layouts and dynamic shared storage for the assembled CUDA translation unit."""

from dataclasses import dataclass, replace

import numpy as np

from .flags import GROUND_FLUX, MOMENTS, QUERY
from sosfuse2.backends import vram_trace
from .cuda_source import kernel_source as kernel_source
from sosfuse2.foundation.harmonics import count, source_size as source_size
from sosfuse2.foundation.spin2 import MODE_COUNT


def padded(L=32):
    return ((count(L) + 31) // 32) * 32


def workspace(L=32):
    # GROUND_FUSED borrows the per-warp Y row for 162 floats.
    return max(count(L), 162)


# Corresponding device types have static size assertions. SharedStorage aligns a
# point array once per block. A sort window holds 256 keys and 256 permutation bytes.
_RAY_FRAME = 15 * 4
_ALIGN_POINT = 16
_POL_SCRATCH = 126 * 4
_SORT_WINDOW = 2 * 256


def general_shared_bytes(L, cfg, warps, phase, first, *, slim_rays=False):
    """Reserve the arrays in Transport::bind_shared for general and KSPLIT kernels."""
    W = cfg.W
    # Moment sums and their corrections are global in first light and wide or split warm launches.
    split = cfg.split_warm or slim_rays
    shared_moments = phase == MOMENTS and not (first or split or W == 15)
    polarized = cfg.general_only
    moments = 4 + count(L) + (MODE_COUNT if polarized else 0) if shared_moments else 0
    block = (moments + 1) * W * 8  # include the ground projection

    projection = (workspace(L) + 8 * W + 33) * 4  # Y, radiance with correction, cosines
    point = 300 + (8 if cfg.strato else 0) + (8 if polarized else 0)  # solar azimuth of a polarized point
    sample = point + (9 + (4 if cfg.strato else 0)) * W * 4
    # In split first light the fused ground sum borrows the Y row.
    fused = cfg.strato and first and phase == MOMENTS and not cfg.split_first
    ground = (162 if fused else 32) * 4
    per_warp = projection + sample + _RAY_FRAME + ground + (_POL_SCRATCH if polarized else 0)

    if cfg.strato and not first:
        per_warp += 16 * (112 if slim_rays else point)  # PointM2 or PointData
        if slim_rays:
            block += _ALIGN_POINT
        if not (split and phase == MOMENTS):
            block += _SORT_WINDOW
    return block + warps * per_warp


@dataclass(frozen=True)
class FastTransport:
    """Compile-time role and layout. Device capacity and input values are selected per call."""

    L: int
    W: int
    role: str
    hg: bool = False
    stage_plane: bool = True
    strato: bool = False
    sh_taps: int = 4
    hg_table: bool = False  # first light reads the angular table instead of summing ground directions

    BATCH = 12
    PAGE_CELLS = 128
    HG_BINS = 64
    HG_PAGE_CELLS = 64
    THREADS = 128
    PROJ_MOMENTS = THREADS // 2  # two wavelength groups per projected moment
    ANGULAR_THREADS = 256
    PAIR_LANES = 8  # one lane per pair in the wide producer

    @property
    def visitor_tile(self):
        return self.THREADS // self.PAIR_LANES // (1 if self.stage_plane else 2)

    @classmethod
    def select(cls, L, cfg, first, phase, boundary=False, ray_limit=False, split=False, ground_sh_l=0):
        role = 'none'
        if cfg.role == 'transport' and not split and not cfg.general_only:
            if not first and not cfg.split_warm and (not cfg.strato or (cfg.c3_fw15 and phase in (MOMENTS, GROUND_FLUX))):
                role = 'warm'
            elif first and not boundary and not ground_sh_l and not cfg.layered and (
                (phase == MOMENTS and ray_limit) or (phase == QUERY and cfg.W == 15 and not ray_limit)
            ):
                # Homogeneous shells (cfg.layered) take first order in the general kernel: the fast first-light
                # ray has no shell walk.
                role = 'first'
        return cls(L, cfg.W, role, hg=role == 'first' and 'TROPO_MIE' not in cfg.flags, strato=cfg.strato)

    @property
    def stride(self):
        # Pairs of adjacent wavelengths, including the final zero pad.
        return 2 * ((self.W + 1) // 2)

    def producer(self, *, angular, phase):
        """Pair the producer with the spline order used by the ray consumer."""
        taps = 3 if angular and phase == MOMENTS and self.W == 15 else 4
        return replace(self, role='angular' if angular else 'direct', sh_taps=taps)

    @property
    def angular_groups(self):
        """Blocks per cell in AngularProjection. Each block owns a group of whole SH orders."""
        moments = self.ANGULAR_THREADS // 2
        return (count(self.L) + moments - 1) // moments + 1

    @property
    def bins(self):
        # Half-period of the highest harmonic sampled at 10/3 intervals per order.
        return (10 * self.L + 2) // 3

    @property
    def sh_nodes(self):
        return self.bins + 3  # both spline stencils use one ghost knot at each end

    @property
    def hg_nodes(self):
        return self.HG_BINS + 5  # six-point angular stencil

    @property
    def direct_shared(self):
        return count(self.L) * self.stride * 4 if self.role == 'direct' and self.stage_plane else 0

    def defines(self):
        if self.role == 'none':
            return ()
        options = [f'-DFAST_WAVE_STRIDE={self.stride}', f'-DFAST_BATCH={self.BATCH}']
        if self.role == 'first':
            options.append('-DFAST_FIRST')
            if self.hg_table:
                options += [f'-DHG_ANGLE_BINS={self.HG_BINS}', f'-DFAST_THREADS={self.THREADS}']
        else:
            options.append('-DFAST_WARM')
            if self.role in ('direct', 'angular'):
                options += ['-DFAST_VPROD_ON', f'-DFAST_THREADS={self.THREADS}']
            if self.role == 'direct':
                options += [f'-DVP_STAGE_PLANE={int(self.stage_plane)}', f'-DVP_VISITOR_TILE={self.visitor_tile}',
                            f'-DVP_PAIR_LANES={self.PAIR_LANES}']
            if self.role == 'angular':
                options += [f'-DSH_ANGLE_BINS={self.bins}', f'-DSH_SPLINE_TAPS={self.sh_taps}']
        return tuple(options)

    def shared_bytes(self, warps):
        """Match Transport::bind_shared, including padding before the aligned point arrays."""
        if self.role == 'warm':
            c32 = 4 * self.W if self.L == 32 else 0
            floats = workspace(self.L) + 4 * self.W + 33 + 33 + c32
            pt_bytes = 160 if self.strato else 144
            per_warp = floats * 4 + _RAY_FRAME + self.BATCH * pt_bytes
            return self.W * 8 + 12 * 4 + warps * per_warp + _ALIGN_POINT + _SORT_WINDOW
        if self.role == 'first':
            # FirstPoint, midpoint profiles and panel widths, ground scratch, ray constants, frame.
            fmp_floats = 7 if self.strato else 6
            ground_floats = 168 if self.strato else 32
            points = self.BATCH * 176 + (self.BATCH + 1) * fmp_floats * 4
            per_warp = points + (ground_floats + 12) * 4 + _RAY_FRAME
            return self.W * 8 + _ALIGN_POINT + warps * per_warp
        return 0


def without_thin(density, air, xp=np):
    """Zero the layer density where it cannot carry a source, by the rule of the transport's live-layer masks."""
    if len(density) > 128:  # the two mask words end here
        return density
    return xp.where(density > xp.float32(1e-7) * xp.asarray(air, dtype='f4'), density, xp.float32(0))


def combined_coefficients(src, c, L=32, xp=None, skip_thin=False):
    """FP32, separate multiply/add operations; never mutate the solver source."""
    xp = np if xp is None else xp
    K = count(L)
    if src.ndim != 3 or src.shape[1] != 10 + 2 * K:
        raise ValueError('E_SH_COMBINE_SHAPE')
    ha = xp.asarray(c['ha'], dtype='f4')
    hs = xp.asarray(c['strato_density'], dtype='f4')
    if skip_thin:
        ha, hs = without_thin(ha, c['hr'], xp), without_thin(hs, c['hr'], xp)
    nc = len(c['chi'])
    a = src[:, 10 : 10 + K] * xp.repeat(ha, nc)[:, None, None]
    b = src[:, 10 + K :] * xp.repeat(hs, nc)[:, None, None]
    return a + b


def pack_planes(planes, L, xp, *, paired=False):
    """Pack [cell, mode, wave] planes consecutively with a zero-padded mode axis.

    The paired layout has adjacent wavelengths in a float2. The final odd lane
    stays zero. Write views of the original coefficients directly into one buffer.
    """
    cells, modes, waves = planes[0].shape
    if modes != count(L) or any(p.shape != planes[0].shape for p in planes[1:]):
        raise ValueError(f'E_SH_AUX_SOURCE: expected matching [cell, {count(L)}, wave] coefficient planes')
    width = padded(L)
    rows = len(planes) * cells
    shape = (rows, (waves + 1) // 2, width, 2) if paired else (rows, waves, width)
    out = xp.zeros(shape, 'f4')
    for i, values in enumerate(planes):
        target = out[i * cells : (i + 1) * cells]
        if paired:
            target[:, :, :modes, 0] = xp.transpose(values[:, :, 0::2], (0, 2, 1))
            if waves > 1:
                target[:, : waves // 2, :modes, 1] = xp.transpose(values[:, :, 1::2], (0, 2, 1))
        else:
            target[:, :, :modes] = xp.transpose(values, (0, 2, 1))
    return out


def pack_waves(values, layout, xp):
    """Fast transport keeps wavelengths contiguous and pads only that axis."""
    cells, modes, waves = values.shape
    if modes != count(layout.L) or waves > layout.stride:
        raise ValueError('E_SH_AUX_SOURCE: coefficients do not fit the fast transport layout')
    out = xp.zeros((cells, modes, layout.stride), 'f4')
    out[:, :, :waves] = values
    return out


def combined_aux(src, c, L=32, xp=None, skip_thin=False):
    xp = np if xp is None else xp
    with vram_trace.item('sh.combine_scratch'):
        values = combined_coefficients(src, c, L, xp, skip_thin)
    return pack_planes((values,), L, xp, paired=True)


def combined_aux_waves(src, c, layout, xp=None, skip_thin=False):
    """Combined FP32 [cell,mode,wave] padded to whole pairs for FastTransport."""
    xp = np if xp is None else xp
    with vram_trace.item('sh.combine_scratch'):
        values = combined_coefficients(src, c, layout.L, xp, skip_thin)
    return pack_waves(values, layout, xp)


def live_sh_cells(c, strato, nh, nc, W):
    """Cells whose aerosol (or stratospheric) density can carry a source; all cells for W = 1 or tall grids."""
    cells = nh * nc
    if W == 1 or nh > 128 or 'ha' not in c or 'hr' not in c:
        return np.arange(cells, dtype='i4')
    cutoff = np.float32(1e-7) * np.asarray(c['hr'], dtype='f4')
    live = np.asarray(c['ha'], dtype='f4') > cutoff
    if strato and 'strato_density' in c:
        live = live | (np.asarray(c['strato_density'], dtype='f4') > cutoff)
    return np.flatnonzero(np.repeat(live, nc)).astype('i4')
