#pragma once

// A block shares one cell's coefficients across the rays that visit it.
// sos_vprod_direct uses wavelength pairs, sos_vprod uses quads.
// vp_visit stages a tile of ray bases, contracts it and writes the corners.

#include "config.cuh"
#include "harmonics.cuh"

#if defined(SINV) && defined(PROD) && defined(STRATO) && FW == 15 && !K_FIRST && SH_L <= 16
#define VP_SPLIT
#endif

#if defined(VP_STAGE_PLANE) || defined(VP_SPLIT)

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void vp_copy4(float *dst, const float *src) {
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"((unsigned)__cvta_generic_to_shared(dst)),
        "l"(src)
        : "memory");
}
__device__ __forceinline__ void vp_copy8(float2 *dst, const float2 *src) {
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"((unsigned)__cvta_generic_to_shared(dst)),
        "l"(src)
        : "memory");
}
__device__ __forceinline__ void vp_copy_wait() {
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::: "memory");
}
#else
__device__ __forceinline__ void vp_copy4(float *dst, const float *src) { *dst = *src; }
__device__ __forceinline__ void vp_copy8(float2 *dst, const float2 *src) { *dst = *src; }
__device__ __forceinline__ void vp_copy_wait() {}
#endif

// Stage SH basis rows for visitors tb..tb+nv-1 (nv <= 32) into shared memory vy[j*K + k].
__device__ __forceinline__ void vp_fill(float *vy, const float *yb, const int *vis_ray, int tb,
                                        int nv, int lane, int wp, int nwp) {
    const int ray = lane < nv ? vis_ray[tb + lane] : 0;
    for (int j = wp; j < nv; j += nwp) {
        const float *src = yb + (int64_t)__shfl_sync(0xffffffffu, ray, j) * K;
        float *dst = vy + j * K;
        for (int k = lane; k < K; k += 32)
            vp_copy4(dst + k, src + k);
    }
}

// Contract the triangular basis in degree order. Each thread keeps one
// vector of wavelengths for every azimuth order until all its stores finish.
template <class Vector, int Width>
__device__ __forceinline__ void vp_contract(const Vector *plane, const float *y, int group,
                                            bool live, float (&a)[SH_L + 1][Width]) {
    constexpr int groups = FAST_WAVE_STRIDE / Width;
#pragma unroll
    for (int m = 0; m <= SH_L; ++m) {
#pragma unroll
        for (int w = 0; w < Width; ++w)
            a[m][w] = 0.f;
    }
    if (!live)
        return;
#pragma unroll
    for (int l = 0; l <= SH_L; ++l) {
#pragma unroll
        for (int m = 0; m <= l; ++m) {
            const int k = ix(l, m);
            const float basis = y[k];
            const Vector c = plane[k * groups + group];
            a[m][0] += basis * c.x;
            a[m][1] += basis * c.y;
            if constexpr (Width == 4) {
                a[m][2] += basis * c.z;
                a[m][3] += basis * c.w;
            }
        }
    }
}

// Pairs sum orders sequentially. Quads preserve the split kernel's butterfly.
__device__ __forceinline__ void vp_record(int sl, float cp, bool live,
                                          const float (&a)[SH_L + 1][2], int pair, float *aero) {
    float2 *out = (float2 *)(aero + (int64_t)sl * AERO_W + 2 * pair);
    if (!live) {
        *out = float2{0.f, 0.f};
        return;
    }
    float s0 = a[0][0], s1 = a[0][1];
    s0 += cp * a[1][0];
    s1 += cp * a[1][1];
    float cm0 = 1.f, cm1 = cp;
    const float cp2 = 2.f * cp;
#pragma unroll
    for (int m = 2; m <= SH_L; ++m) {
        const float cm2 = cp2 * cm1 - cm0;
        s0 += cm2 * a[m][0];
        s1 += cm2 * a[m][1];
        cm0 = cm1;
        cm1 = cm2;
    }
    *out = float2{s0, s1};
}

#ifdef VP_SPLIT
// The last quad includes a zero padding wavelength.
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

#endif // VP_SPLIT

// Independent slot/cp loads precede each batch's stores; pad waves stay zero.
template <int Width>
__device__ __forceinline__ void vp_publish_records(int begin, int end, bool live,
                                                   const int *rec_slot, const int2 *c0cp,
                                                   const float (&a)[SH_L + 1][Width], int group,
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
                vp_record(slot[i], __int_as_float(cp[i]), live, a, group, aero);
    }
}

// A visitor is one ray in this cell. Its records share the polar basis y,
// but each record has its own azimuth cosine in c0cp. Idle lanes still
// participate in both barriers, including the unused pairs of a narrow pass.
template <int Tile, int LanesPerVisitor, class Vector>
__device__ __forceinline__ void vp_visit(const Vector *plane, float *tile_y, bool live,
                                          int begin, int end, const float *yb, const int *vis_ray,
                                          const int *vis_rbeg, const int *rec_slot,
                                          const int2 *c0cp, float *aero) {
    constexpr int width = sizeof(Vector) / sizeof(float);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, warps = blockDim.x >> 5;
    const int visitor = tid / LanesPerVisitor, group = tid % LanesPerVisitor;
    if (live && begin < end)
        vp_fill(tile_y, yb, vis_ray, begin, min(Tile, end - begin), lane, warp, warps);

    for (int base = begin; base < end; base += Tile) {
        if (live)
            vp_copy_wait();
        __syncthreads();  // plane and basis rows are visible to the block
        const int v = base + visitor;
        const bool active = visitor < min(Tile, end - base) && group < FAST_WAVE_STRIDE / width;
        int first = 0, last = 0;
        float a[SH_L + 1][width];
        if (active) {
            first = vis_rbeg[v];
            last = vis_rbeg[v + 1];
            vp_contract(plane, tile_y + visitor * K, group, live, a);
        }
        __syncthreads();  // reuse tile_y while writing the current records
        if (live && base + Tile < end)
            vp_fill(tile_y, yb, vis_ray, base + Tile, min(Tile, end - base - Tile), lane, warp, warps);
        if (active)
            vp_publish_records(first, last, live, rec_slot, c0cp, a, group, aero);
    }
    if (live && begin >= end)
        vp_copy_wait();  // finish any plane copies even for an empty visitor list
}

// Inactive rows still write zeros. Keep all rows when the mask cannot cover the grid.
__device__ __forceinline__ bool vp_live(int ir, int nh, const float *hr, const float *ha,
                                        const float *st_density) {
    if (FW == 1 || nh > 128)
        return true;
    const float cutoff = SKIP_TAU * hr[ir];
    return ha[ir] > cutoff || (st_density && st_density[ir] > cutoff);
}

#endif // VP_STAGE_PLANE || VP_SPLIT
