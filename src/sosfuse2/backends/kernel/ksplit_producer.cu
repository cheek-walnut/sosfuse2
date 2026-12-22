// Column-record aerosol producer for KSPLIT (solve/ksplit.py) and shared ray SH basis builder.
//
// Entry points:
//   - sos_vprod_y: compute triangular SH basis Y_lm for each ray direction (shared with direct fast warm).
//   - sos_vprod:   contract paired SH coefficients per source cell over visitor blocks (SH_L <= 16, FW == 15).

#include "common/config.cuh"
#include "common/harmonics.cuh"
#include "common/visitors.cuh"

// Compute triangular SH basis Y_lm for each ray (one warp per ray).
extern "C" __global__ void __launch_bounds__(128)
    sos_vprod_y(int nray, const float *dirs, const float *aa, const float *bb, const float *dd,
                float *yout) {
    const int lane = threadIdx.x & 31,
              t = (int)blockIdx.x * ((int)blockDim.x >> 5) + ((int)threadIdx.x >> 5);
    if (t >= nray)
        return;
    const float *d = dirs + 3 * (int64_t)t;
    sh_basis(d[2], hypotf(d[0], d[1]), lane, yout + (int64_t)t * K, aa, bb, dd);
}

#ifdef VP_SPLIT
constexpr int VP_TILE = 32;

__device__ __forceinline__ void vp_load_coefficients(float4 *plane, const float *src_sh, int cell,
                                                     int tid) {
    float *dst = (float *)plane;
    const float2 *src = (const float2 *)src_sh + (int64_t)cell * ((FW + 1) / 2) * KPAD;
    for (int i = tid; i < 8 * K; i += blockDim.x) {
        const int pair = i / K, k = i - pair * K;
        vp_copy8((float2 *)(dst + k * 16 + 2 * pair), src + pair * KPAD + k);
    }
}

// One thread per wavelength quad. Stage the transposed plane once per cell.
extern "C" __global__ void __launch_bounds__(128)
    sos_vprod(const int *blk, const int *vis_rbeg, const int *vis_ray, const int *rec_slot,
              const int2 *c0cp, const float *yb, const float *src_sh, const float *hr,
              const float *ha, const float *st_density, int nh, int nc, float *aero) {
    __shared__ float4 vp_c[K * 4];    // [mode][wave quad], wave 15 is padding
    __shared__ float vp_y[VP_TILE * K];  // one row per visiting ray
    const int b = blockIdx.x, cell = blk[3 * b], v0 = blk[3 * b + 1], v1 = blk[3 * b + 2];
    const bool live = vp_live(cell / nc, nh, hr, ha, st_density);

    if (live)
        vp_load_coefficients(vp_c, src_sh, cell, threadIdx.x);
    vp_visit<VP_TILE, 4>(vp_c, vp_y, live, v0, v1, yb, vis_ray, vis_rbeg, rec_slot, c0cp, aero);
}
#endif
