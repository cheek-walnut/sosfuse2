#pragma once

// Batched Gauss-Legendre quadrature nodes, Simpson optical-depth panels,
// half-warp sample pairing, and Ampere cp.async tile staging helpers.
// Compare Simpson panel weights with backends/numpy_reference.py::SimpsonPrefix.

#include "config.cuh"
#include "geometry.cuh"
#include "profiles.cuh"

// Each lane caches one Gauss-Legendre node when nq <= 32.
struct NodeWeights {
    float u, w;
};

__device__ __forceinline__ NodeWeights quadrature_node(int node, int nq, bool active,
                                                       const float *gu, const float *gw,
                                                       float cached_u, float cached_w) {
    if (nq <= 32)
        return {__shfl_sync(0xffffffffu, cached_u, node), __shfl_sync(0xffffffffu, cached_w, node)};
    return active ? NodeWeights{gu[node], gw[node]} : NodeWeights{};
}

// Map warp lanes to wavelengths and paired even/odd quadrature samples.
// On an odd tail the upper half-warp still joins shuffles while addressing the even sample.
struct SampleLane {
    static constexpr int half_width = 16;
    int wave, sample;
    bool active, odd;

    static __device__ __forceinline__ SampleLane paired(int lane, int step, int end) {
        const bool upper = lane >= half_width;
        const int w = lane % half_width;
        const bool has_odd = step + 1 < end;
        return {w, upper && has_odd ? step + 1 : step, w < FW && (!upper || has_odd), has_odd};
    }

#ifdef SLIM_RAYS
    static constexpr bool default_paired = true;
#else
    static constexpr bool default_paired = false;
#endif

    template <bool Paired = default_paired>
    static __device__ __forceinline__ SampleLane for_step(int lane, int step, int end) {
        if constexpr (Paired)
            return paired(lane, step, end);
        return {lane, step, lane < FW, step + 1 < end};
    }
};
static_assert(FW <= SampleLane::half_width, "E_SAMPLE_LANES");

static_assert(FAST_BATCH > 0 && FAST_BATCH + 1 <= 32, "E_PANEL_BATCH");
#ifdef FAST_VPROD_ON
static_assert(FAST_BATCH + 1 <= SampleLane::half_width, "E_SLIM_PANEL_BATCH");
static_assert(FAST_THREADS % 32 == 0, "E_FAST_WARPS");
#endif

struct EndpointProfiles {
    float start[NCOMP], end[NCOMP];
    float start_st, end_st;
};

// Lanes 0 and 1 evaluate the segment endpoints and broadcast them across the warp.
template <class Profile>
__device__ __forceinline__ EndpointProfiles endpoint_profiles(const PathSegment &path,
                                                              const Profile &profile, int lane) {
    float values[NCOMP] = {}, strato = 0.f;
    if (lane < 2) {
        const float height = path.height(lane == 0 ? path.start() : path.end());
        profile_at(height, profile, values, strato);
    }
    EndpointProfiles ends;
#pragma unroll
    for (int k = 0; k < NCOMP; ++k) {
        ends.start[k] = __shfl_sync(0xffffffffu, values[k], 0);
        ends.end[k] = __shfl_sync(0xffffffffu, values[k], 1);
    }
    ends.start_st = __shfl_sync(0xffffffffu, strato, 0);
    ends.end_st = __shfl_sync(0xffffffffu, strato, 1);
    return ends;
}

// Midpoint profile and 1/6 panel width staged per Simpson panel.
struct PanelSample {
    float prof[NCOMP];
#ifdef STRATO
    float st_prof;
#endif
    float width6;

    __device__ __forceinline__ void store(const float *values, float strato) {
#pragma unroll
        for (int k = 0; k < NCOMP; ++k)
            prof[k] = values[k];
#ifdef STRATO
        st_prof = strato;
#else
        (void)strato;
#endif
    }
};
static_assert(sizeof(PanelSample) == (NCOMP + 1 + ProfilePolicy::strato) * sizeof(float),
              "E_PANEL_SAMPLE_LAYOUT");

struct PanelBounds {
    float left, right;
    bool active;

    __device__ __forceinline__ float midpoint() const { return (left + right) * .5f; }
};

// Node i closes panel i; in the final batch, lane `count` closes the tail panel to path.end().
__device__ __forceinline__ PanelBounds panel_bounds(const PathSegment &path, int lane, int count,
                                                    bool last, float node, float previous) {
    const float left = __shfl_up_sync(0xffffffffu, node, 1);
    return {lane == 0 ? previous : left, last && lane == count ? path.end() : node,
            lane < count + (last ? 1 : 0)};
}

// Running Simpson optical-depth prefix across paired even/odd samples in one warp.
struct PairedPrefix {
    float left = 0.f, integral = 0.f;

    // Slim warm path fuses explicitly; first light follows the launch's --fmad option.
    template <bool UseFma>
    static __device__ __forceinline__ float panel(float acc, float width6, float a, float b,
                                                  float mid) {
        if constexpr (UseFma)
            return fmaf(width6, fmaf(4.f, mid, a + b), acc);
        return acc + width6 * ((a + b) + 4.f * mid);
    }

    template <bool UseFma>
    __device__ __forceinline__ float advance(int lane, const SampleLane &owner, float width6,
                                             float node, float midpoint) {
        constexpr int shift = SampleLane::half_width;
        const float even_node = __shfl_up_sync(0xffffffffu, node, shift);
        if (lane < FW)
            integral = panel<UseFma>(integral, width6, left, node, midpoint);
        const float even_prefix = __shfl_up_sync(0xffffffffu, integral, shift);
        float here = integral;
        if (lane >= shift && owner.active)
            here = panel<UseFma>(even_prefix, width6, even_node, node, midpoint);
        const float odd_prefix = __shfl_down_sync(0xffffffffu, here, shift);
        const float odd_node = __shfl_down_sync(0xffffffffu, node, shift);
        if (lane < FW) {
            integral = owner.odd ? odd_prefix : integral;
            left = owner.odd ? odd_node : node;
        }
        return here;
    }
};

// Preserve even-then-odd Kahan summation order across a paired half-warp step.
template <int Components>
__device__ __forceinline__ void accumulate_pair(int lane, const SampleLane &owner,
                                                const float *values, float *sum,
                                                float *correction) {
#pragma unroll
    for (int k = 0; k < Components; ++k) {
        const float odd = __shfl_down_sync(0xffffffffu, values[k], SampleLane::half_width);
        if (lane < FW) {
            kah(sum[k], correction[k], values[k]);
            if (owner.odd)
                kah(sum[k], correction[k], odd);
        }
    }
}

// ---- Ampere cp.async helpers shared by direct and KSPLIT aerosol producers ----

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define VP_CP_ASYNC
#endif

__device__ __forceinline__ void vp_copy4(float *dst, const float *src) {
#ifdef VP_CP_ASYNC
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(
                     (unsigned)__cvta_generic_to_shared(dst)),
                 "l"(src)
                 : "memory");
#else
    *dst = *src;
#endif
}

__device__ __forceinline__ void vp_copy8(float2 *dst, const float2 *src) {
#ifdef VP_CP_ASYNC
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(
                     (unsigned)__cvta_generic_to_shared(dst)),
                 "l"(src)
                 : "memory");
#else
    *dst = *src;
#endif
}

__device__ __forceinline__ void vp_copy_wait() {
#ifdef VP_CP_ASYNC
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::: "memory");
#endif
}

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

// Partition a block's dynamic shared memory in declaration order, matching backends/sh_layout.py.
struct SharedStorage {
    unsigned char *base;
    int warp, warps;
    unsigned int used = 0;

    template <class T>
    __device__ __forceinline__ T *array(int count) {
        static_assert(sizeof(T) % sizeof(float) == 0, "E_SHARED_WORDS");
        static_assert(alignof(T) <= alignof(float4), "E_SHARED_ALIGNMENT");
        constexpr unsigned int mask = alignof(T) - 1;
        const unsigned int offset = alignof(T) > alignof(float) ? (used + mask) & ~mask : used;
        used = offset + count * sizeof(T);
        return reinterpret_cast<T *>(base + offset);
    }

    template <class T>
    __device__ __forceinline__ T *per_warp(int count) {
        return array<T>(warps * count) + warp * count;
    }
};
