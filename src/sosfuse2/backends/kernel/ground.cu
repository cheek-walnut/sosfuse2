// ---- Ground phase sums ----
// Read profiles.cu for the phase functions and policy.cu for the choice of ground path.
// The fused path shares direction samples between the two aerosol layers.
// Compare tropo_phase, mie_phase and _transport in numpy_reference.py.

#ifndef LUT_ONLY

// TROPO_MIE uses a per-wavelength phase table per
// steradian behind the asca pointer: asca[0..FW) as before, table node i of wavelength w at
// asca[FW+i*FW+w], u=-1+i*2/TROPO_LUT_BINS.
#define TROPO_LUT_BINS 16384
#if defined(GF_ON) && (!defined(STRATO) || STRATO_LUT_BINS != TROPO_LUT_BINS)
#error E_TROPO_MIE_GF_REQUIRES_STRATO_MIE_LUT_FINE
#endif
__device__ __forceinline__ float tropo_phase(float u, int w, const float *lut) {
    return PhaseKnot::locate(u, TROPO_LUT_BINS).read(lut, w);
}
// Paired ground phase of direction j for wavelength w: the hg site's m0/m1 expressions, Mie table
// instead of hg.
template <class Point>
__device__ __forceinline__ float tropo_pair(const Point &s, const float *gdir, int64_t j, int w,
                                            const float *lut) {
    float m0 = s.mu * gdir[3 * j + 2] + s.exd * gdir[3 * j], m1 = fabsf(s.eyd) * gdir[3 * j + 1];
    return (tropo_phase(clip(m0 + m1, -1, 1), w, lut) + tropo_phase(clip(m0 - m1, -1, 1), w, lut)) /
           2.f;
}

#ifdef GROUND_SH_L
#if !defined(GF_ON) || defined(TROPO_MIE)
#error E_GROUND_SH_PATH
#endif
#define GSH_SIDE (GROUND_SH_GRID + 3)
// The SH convolution is synthesized once per cell on a polar/azimuth grid.
// Ghost rows/columns are synthesized too, including the polar reflection.
// Catmull-Rom interpolation retains the signed SH sum (no intensity clipping).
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
    bool any = false;
    for (int c = 0; c < 4; c++)
        any |= goff[s.cell[c]] != goff[s.cell[c] + 1];
    if (!any)
        return;
    if (lane < TW) {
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
                    const float2 v = ((const float2 *)coeff)[row * FW + GW(lane)];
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
#endif

// The lower half reads the plus direction and the upper half reads the
// mirror. Exchange both Mie values when the troposphere also uses a LUT.
// The final short group uses the same arithmetic one direction at a time.
template <int Count>
__device__ __forceinline__ void sum_ground_group(int lane, int k, const PhaseKnot *nodes,
                                                const float *gph, const float *gq, float swc,
                                                const float *st_chi, const float *tr_lut,
                                                float &accw, float &st_acc) {
    const int w = lane & 15;
    float strato[Count] = {}, g[Count] = {};
    [[maybe_unused]] float tropo[Count] = {};  // only the two-LUT specialization
#pragma unroll
    for (int q = 0; q < Count; ++q) {
        if (w < TW) {
            const PhaseKnot node = nodes[k + q];
            strato[q] = node.read(st_chi + 33 * FW, GW(w));
            if constexpr (TransportPolicy::tropo_mie)
                tropo[q] = node.read(tr_lut, GW(w));
        }
        if (lane < TW)
            g[q] = gq[(k + q) * FW];
    }
#pragma unroll
    for (int q = 0; q < Count; ++q) {
        const float minus = __shfl_down_sync(0xffffffffu, strato[q], 16);
        if constexpr (TransportPolicy::tropo_mie) {
            const float lower_minus = __shfl_down_sync(0xffffffffu, tropo[q], 16);
            if (lane < TW)
                accw += (swc * ((tropo[q] + lower_minus) / 2.f)) * g[q];
        } else if (lane < TW) {
            accw += (swc * gph[k + q]) * g[q];
        }
        if (lane < TW)
            st_acc += (swc * ((strato[q] + minus) / 2.f)) * g[q];
    }
}

// The 162-float scratch holds 32 HG phases and two 32-knot rows with one
// knot between them. A warp row may be only four-byte aligned, including
// the last row in a single-warp launch with section clocks.
template <class Pt>
__device__ __forceinline__ void gf_sums(const Pt &s, int lane, float *gph, const int64_t *goff,
                                        const float *gdir, const float *gval, const float *st_chi,
                                        float aerosol_g, float &accw, float &st_acc,
                                        const float *tr_lut) {
    const int w = lane & 15;
    const float pmu = s.mu, pexd = s.exd, paey = fabsf(s.eyd);
    auto *knots = reinterpret_cast<PhaseKnot *>(gph + 32);
    for (int corner = 0; corner < 4; corner++) {
        int cc = s.cell[corner];
        const float swc = s.sw[corner];
        const int64_t je = goff[cc + 1];
        for (int64_t j0 = goff[cc]; j0 < je; j0 += 32) {
            int64_t j = j0 + lane;
            if (j < je) {
                float m0 = pmu * gdir[3 * j + 2] + pexd * gdir[3 * j], m1 = paey * gdir[3 * j + 1];
                float up = clip(m0 + m1, -1, 1), um = clip(m0 - m1, -1, 1);
                if constexpr (!TransportPolicy::tropo_mie)
                    gph[lane] = (hg(up, aerosol_g) + hg(um, aerosol_g)) / 2.f;
                knots[lane] = PhaseKnot::locate(up, STRATO_LUT_BINS);
                knots[33 + lane] = PhaseKnot::locate(um, STRATO_LUT_BINS);
            }
            __syncwarp();
            const int count = (int)((je - j0) < 32 ? (je - j0) : 32);
            const PhaseKnot *gs = knots + (lane < 16 ? 0 : 33);
            const float *gq = gval + j0 * FW + GW(w);
            int k = 0;
            for (; k + GFG <= count; k += GFG)
                sum_ground_group<GFG>(lane, k, gs, gph, gq, swc, st_chi, tr_lut, accw, st_acc);
            for (; k < count; ++k)
                sum_ground_group<1>(lane, k, gs, gph, gq, swc, st_chi, tr_lut, accw, st_acc);
            __syncwarp();
        }
    }
}
#endif // !LUT_ONLY
