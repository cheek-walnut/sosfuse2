#pragma once

// First-order ground-reflected phase sums shared by first_light.cu and fused_transport.cu.
// Compare tropo_phase, mie_phase and _transport in backends/numpy_reference.py.

#include "config.cuh"
#include "geometry.cuh"
#include "profiles.cuh"

#ifndef GFG
#define GFG 8
#endif

// Mirrored ground-direction phase average for tropospheric Mie LUT.
template <class Point>
__device__ __forceinline__ float tropo_pair(const Point &s, const float *gdir, int64_t j, int w,
                                            const float *lut) {
    const float m0 = s.mu * gdir[3 * j + 2] + s.exd * gdir[3 * j];
    const float m1 = fabsf(s.eyd) * gdir[3 * j + 1];
    return (tropo_phase(clip(m0 + m1, -1, 1), w, lut) +
            tropo_phase(clip(m0 - m1, -1, 1), w, lut)) /
           2.f;
}

template <class Point>
__device__ __forceinline__ float ground_phase_at(const Point &s, const float *gdir,
                                                 const float *tr_lut, const float *shared_phase,
                                                 int64_t start, int slot, int w) {
    if constexpr (ProfilePolicy::tropo_mie)
        return tropo_pair(s, gdir, start + slot, w, tr_lut);
    return shared_phase[slot];
}

// Tropospheric-only ground sum. StreamMie=true streams Mie directions one by one to curb registers.
template <bool StreamMie = false, class Point>
__device__ __forceinline__ float
tropo_ground_sum(const Point &s, const int64_t *goff, const float *gdir, const float *gval,
                 const float *tr_lut, float aerosol_g, int lane, float *shared_phase) {
    float sum = 0.f;
    for (int corner = 0; corner < 4; ++corner) {
        const int cell = s.cell[corner];
        const int64_t end = goff[cell + 1];
        const float weight = s.sw[corner];
        for (int64_t start = goff[cell]; start < end; start += 32) {
            if constexpr (!ProfilePolicy::tropo_mie) {
                const int64_t j = start + lane;
                if (j < end) {
                    const float m0 = s.mu * gdir[3 * j + 2] + s.exd * gdir[3 * j];
                    const float m1 = fabsf(s.eyd) * gdir[3 * j + 1];
                    shared_phase[lane] = (hg(clip(m0 + m1, -1.f, 1.f), aerosol_g) +
                                          hg(clip(m0 - m1, -1.f, 1.f), aerosol_g)) /
                                         2.f;
                }
                __syncwarp();
            }
            if (lane < FW) {
                const int count = (int)min(end - start, (int64_t)32);
                const float *values = gval + start * FW + lane;
                int k = 0;
                if constexpr (!(StreamMie && ProfilePolicy::tropo_mie)) {
                    for (; k + 8 <= count; k += 8) {
                        float light[8], phase[8];
#pragma unroll
                        for (int q = 0; q < 8; ++q) {
                            light[q] = values[(k + q) * FW];
                            phase[q] =
                                ground_phase_at(s, gdir, tr_lut, shared_phase, start, k + q, lane);
                        }
#pragma unroll
                        for (int q = 0; q < 8; ++q)
                            sum += (weight * phase[q]) * light[q];
                    }
                }
                for (; k < count; ++k) {
                    const float phase =
                        ground_phase_at(s, gdir, tr_lut, shared_phase, start, k, lane);
                    sum += (weight * phase) * values[k * FW];
                }
            }
            if constexpr (!ProfilePolicy::tropo_mie)
                __syncwarp();
        }
    }
    return sum;
}

// Fused tropo + strato ground sum: lower half-warp reads plus directions, upper half-warp reads
// mirrored directions, then exchanges via shuffle.
template <int Count>
__device__ __forceinline__ void sum_ground_group(int lane, int k, const PhaseKnot *nodes,
                                                 const float *gph, const float *gq, float swc,
                                                 const float *st_chi, const float *tr_lut,
                                                 float &accw, float &st_acc) {
    const int w = lane & 15;
    float strato[Count] = {}, g[Count] = {};
    [[maybe_unused]] float tropo[Count] = {};
#pragma unroll
    for (int q = 0; q < Count; ++q) {
        if (w < FW) {
            const PhaseKnot node = nodes[k + q];
            strato[q] = node.read(st_chi + 33 * FW, w);
            if constexpr (ProfilePolicy::tropo_mie)
                tropo[q] = node.read(tr_lut, w);
        }
        if (lane < FW)
            g[q] = gq[(k + q) * FW];
    }
#pragma unroll
    for (int q = 0; q < Count; ++q) {
        const float minus = __shfl_down_sync(0xffffffffu, strato[q], 16);
        if constexpr (ProfilePolicy::tropo_mie) {
            const float lower_minus = __shfl_down_sync(0xffffffffu, tropo[q], 16);
            if (lane < FW)
                accw += (swc * ((tropo[q] + lower_minus) / 2.f)) * g[q];
        } else if (lane < FW) {
            accw += (swc * gph[k + q]) * g[q];
        }
        if (lane < FW)
            st_acc += (swc * ((strato[q] + minus) / 2.f)) * g[q];
    }
}

// 162-float scratch layout: 32 HG phases followed by two 32-knot rows with one padding knot.
template <class Pt>
__device__ __forceinline__ void gf_sums(const Pt &s, int lane, float *gph, const int64_t *goff,
                                        const float *gdir, const float *gval, const float *st_chi,
                                        float aerosol_g, float &accw, float &st_acc,
                                        const float *tr_lut) {
    const int w = lane & 15;
    const float pmu = s.mu, pexd = s.exd, paey = fabsf(s.eyd);
    auto *knots = reinterpret_cast<PhaseKnot *>(gph + 32);
    for (int corner = 0; corner < 4; corner++) {
        const int cc = s.cell[corner];
        const float swc = s.sw[corner];
        const int64_t je = goff[cc + 1];
        for (int64_t j0 = goff[cc]; j0 < je; j0 += 32) {
            const int64_t j = j0 + lane;
            if (j < je) {
                const float m0 = pmu * gdir[3 * j + 2] + pexd * gdir[3 * j];
                const float m1 = paey * gdir[3 * j + 1];
                const float up = clip(m0 + m1, -1, 1), um = clip(m0 - m1, -1, 1);
                if constexpr (!ProfilePolicy::tropo_mie)
                    gph[lane] = (hg(up, aerosol_g) + hg(um, aerosol_g)) / 2.f;
                knots[lane] = PhaseKnot::locate(up, STRATO_LUT_BINS);
                knots[33 + lane] = PhaseKnot::locate(um, STRATO_LUT_BINS);
            }
            __syncwarp();
            const int count = (int)((je - j0) < 32 ? (je - j0) : 32);
            const PhaseKnot *gs = knots + (lane < 16 ? 0 : 33);
            const float *gq = gval + j0 * FW + w;
            int k = 0;
            for (; k + GFG <= count; k += GFG)
                sum_ground_group<GFG>(lane, k, gs, gph, gq, swc, st_chi, tr_lut, accw, st_acc);
            for (; k < count; ++k)
                sum_ground_group<1>(lane, k, gs, gph, gq, swc, st_chi, tr_lut, accw, st_acc);
            __syncwarp();
        }
    }
}

#ifdef GROUND_SH_L
#define GSH_SIDE (GROUND_SH_GRID + 3)

__device__ __forceinline__ void ground_cubic(float t, float *w) {
    const float t2 = t * t, t3 = t2 * t;
    w[0] = -.5f * t + t2 - .5f * t3;
    w[1] = 1.f - 2.5f * t2 + 1.5f * t3;
    w[2] = .5f * t + 2.f * t2 - 1.5f * t3;
    w[3] = -.5f * t2 + .5f * t3;
}

__device__ __forceinline__ void ground_sh_sums(const Sample &s, int lane, const int64_t *goff,
                                               const float *unused, const float *coeff, float &accw,
                                               float &st_acc) {
    (void)unused;
    bool any = false;
    for (int c = 0; c < 4; c++)
        any |= goff[s.cell[c]] != goff[s.cell[c] + 1];
    if (!any)
        return;
    if (lane < FW) {
        const float theta = atan2f(hypotf(s.exd, s.eyd), s.mu) * (GROUND_SH_GRID / (float)PI);
        const float phi = atan2f(fabsf(s.eyd), s.exd) * (GROUND_SH_GRID / (float)PI);
        const int it = min((int)theta, GROUND_SH_GRID - 1), ip = min((int)phi, GROUND_SH_GRID - 1);
        float wt[4], wp[4];
        ground_cubic(theta - it, wt);
        ground_cubic(phi - ip, wp);
        for (int corner = 0; corner < 4; corner++) {
            const int cc = s.cell[corner];
            if (goff[cc] == goff[cc + 1])
                continue;
            float a = 0.f, b = 0.f;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                float ar = 0.f, br = 0.f;
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const int64_t row = ((int64_t)cc * GSH_SIDE + it + i) * GSH_SIDE + ip + j;
                    const float2 v = ((const float2 *)coeff)[row * FW + lane];
                    ar += wp[j] * v.x;
                    br += wp[j] * v.y;
                }
                a += wt[i] * ar;
                b += wt[i] * br;
            }
            accw += s.sw[corner] * a;
            st_acc += s.sw[corner] * b;
        }
    }
}
#endif // GROUND_SH_L
