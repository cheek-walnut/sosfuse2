// Column-record aerosol producer for KSPLIT (solve/ksplit.py) and shared ray SH basis builder.
//
// Entry points:
//   - sos_vprod_y: compute triangular SH basis Y_lm for each ray direction (shared with direct fast warm).
//   - sos_vprod:   contract paired SH coefficients per source cell over visitor blocks (SH_L <= 16, FW == 15).

#include "common/config.cuh"
#include "common/harmonics.cuh"
#include "common/panels.cuh"
#include "common/profiles.cuh"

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

#if defined(SINV) && defined(PROD) && defined(STRATO) && FW == 15 && !K_FIRST && SH_L <= 16
#define VP_TILE 32

// Azimuthal cosine synthesis + fixed butterfly reduction over m for wave quad q (4q..4q+3).
__device__ __forceinline__ void vp_record(int sl, float cp, bool live,
                                          const float (&a)[SH_L + 1][4], int q, float *aero) {
    float4 *out = (float4 *)(aero + (int64_t)sl * AERO_W + 4 * q);
    if (!live) {
        *out = make_float4(0.f, 0.f, 0.f, 0.f);
        return;
    }
    float cm[33];
    cm[0] = 1;
    cm[1] = cp;
#pragma unroll
    for (int m = 2; m < 33; m++)
        cm[m] = (2.f * cp) * cm[m - 1] - cm[m - 2];
    const float c32t = 0.f;  // SH_L <= 16: no m = 32 coefficient
    float res[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        float p[16];
#pragma unroll
        for (int j = 0; j < 16; j++) {
            float lo = (j <= SH_L) ? cm[j] * a[min(j, SH_L)][i] : 0.f;
            if (j == 0)
                lo += c32t;
            const float hi = (j + 16 <= SH_L) ? cm[j + 16] * a[min(j + 16, SH_L)][i] : 0.f;
            p[j] = lo + hi;
        }
#pragma unroll
        for (int j = 0; j < 8; j++)
            p[j] = p[j] + p[j + 8];
#pragma unroll
        for (int j = 0; j < 4; j++)
            p[j] = p[j] + p[j + 4];
        p[0] = p[0] + p[2];
        p[1] = p[1] + p[3];
        res[i] = p[0] + p[1];
    }
    *out = make_float4(res[0], res[1], res[2], res[3]);
}

__device__ __forceinline__ void vp_load_coefficients(float4 *plane, const float *src_sh, int cell,
                                                     int tid) {
    float *dst = (float *)plane;
    const float2 *src = (const float2 *)src_sh + (int64_t)cell * ((FW + 1) / 2) * KPAD;
    for (int i = tid; i < 8 * K; i += blockDim.x) {
        const int pair = i / K, k = i - pair * K;
        vp_copy8((float2 *)(dst + k * 16 + 2 * pair), src + pair * KPAD + k);
    }
}

__device__ __forceinline__ void vp_contract(const float4 *plane, const float *y, int quad,
                                            bool live, float (&a)[SH_L + 1][4]) {
#pragma unroll
    for (int m = 0; m <= SH_L; ++m) {
        a[m][0] = 0.f;
        a[m][1] = 0.f;
        a[m][2] = 0.f;
        a[m][3] = 0.f;
    }
    if (live) {
#pragma unroll
        for (int l = 0; l <= SH_L; ++l) {
#pragma unroll
            for (int m = 0; m <= l; ++m) {
                const int k = ix(l, m);
                const float basis = y[k];
                const float4 c = plane[k * 4 + quad];
                a[m][0] += basis * c.x;
                a[m][1] += basis * c.y;
                a[m][2] += basis * c.z;
                a[m][3] += basis * c.w;
            }
        }
    }
}

__device__ __forceinline__ void vp_publish_records(int begin, int end, bool live,
                                                   const int *rec_slot, const int2 *c0cp,
                                                   const float (&a)[SH_L + 1][4], int quad,
                                                   float *aero) {
    for (int rb = begin; rb < end; rb += 8) {
        const int count = min(8, end - rb);
        int slot[8], cp[8];
#pragma unroll
        for (int i = 0; i < 8; ++i)
            slot[i] = i < count ? rec_slot[rb + i] : 0;
#pragma unroll
        for (int i = 0; i < 8; ++i)
            cp[i] = (live && i < count) ? c0cp[slot[i] >> 2].y : 0;
#pragma unroll
        for (int i = 0; i < 8; ++i)
            if (i < count)
                vp_record(slot[i], __int_as_float(cp[i]), live, a, quad, aero);
    }
}

extern "C" __global__ void __launch_bounds__(128)
    sos_vprod(const int *blk, const int *vis_rbeg, const int *vis_ray, const int *rec_slot,
              const int2 *c0cp, const float *yb, const float *src_sh, const float *hr,
              const float *ha, const float *st_density, int nh, int nc, float *aero) {
    __shared__ float4 vp_c[K * 4];
    __shared__ float vp_y[VP_TILE * K];
    const int b = blockIdx.x, cell = blk[3 * b], v0 = blk[3 * b + 1], v1 = blk[3 * b + 2];
    const int tid = threadIdx.x, vl = tid >> 2, q = tid & 3, lane = tid & 31, wp = tid >> 5,
              nwp = (int)blockDim.x >> 5;
    bool live = true;
    if (nh <= 128) {
        const int ir = cell / nc;
        const float r = hr[ir];
        live = (ha[ir] > SKIP_TAU * r) || (st_density[ir] > SKIP_TAU * r);
    }
    if (live) {
        vp_load_coefficients(vp_c, src_sh, cell, tid);
        if (v0 < v1)
            vp_fill(vp_y, yb, vis_ray, v0, min(VP_TILE, v1 - v0), lane, wp, nwp);
    }
    for (int tb = v0; tb < v1; tb += VP_TILE) {
        const int nv = min(VP_TILE, v1 - tb);
        if (live)
            vp_copy_wait();
        __syncthreads();
        const int v = tb + vl;
        int r0 = 0, r1 = 0;
        float a[SH_L + 1][4];
        if (vl < nv) {
            r0 = vis_rbeg[v];
            r1 = vis_rbeg[v + 1];
            vp_contract(vp_c, vp_y + vl * K, q, live, a);
        }
        __syncthreads();
        if (live && tb + VP_TILE < v1)
            vp_fill(vp_y, yb, vis_ray, tb + VP_TILE, min(VP_TILE, v1 - tb - VP_TILE), lane, wp,
                    nwp);
        if (vl < nv)
            vp_publish_records(r0, r1, live, rec_slot, c0cp, a, q, aero);
    }
    if (live && v0 >= v1)
        vp_copy_wait();
}
#endif
