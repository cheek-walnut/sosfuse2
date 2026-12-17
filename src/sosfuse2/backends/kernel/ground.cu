// ---- Ground phase sums ----
// Read profiles.cu for the phase functions and policy.cu for the choice of ground path.
// The fused path shares direction samples between the two aerosol layers.
// Compare tropo_phase, mie_phase and _transport in numpy_reference.py.

#ifndef LUT_ONLY

// TROPO_MIE uses a per-wavelength phase table per
// steradian behind the asca pointer: asca[0..FW) as before, table node i of wavelength w at
// asca[FW+i*FW+w], u=-1+i*2/TROPO_LUT_BINS.
#define TROPO_LUT_BINS 16384
#define TROPO_LUT (asca + FW)
#if defined(GF_ON) && (!defined(STRATO) || STRATO_LUT_BINS != TROPO_LUT_BINS)
#error E_TROPO_MIE_GF_REQUIRES_STRATO_MIE_LUT_FINE
#endif
__device__ __forceinline__ float tropo_phase(float u, int w, const float *lut) {
    float x = (clip(u, -1.f, 1.f) + 1.f) * (float)(TROPO_LUT_BINS / 2);
    int i = min((int)x, TROPO_LUT_BINS - 1);
    float f = x - (float)i;
    float a = lut[i * FW + w], b = lut[(i + 1) * FW + w];
    return a + f * (b - a);
}
// Paired ground phase of direction j for wavelength w: the hg site's m0/m1 expressions, Mie table
// instead of hg.
__device__ __forceinline__ float tropo_pair(const Sample &s, const float *gdir, int64_t j, int w,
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

// Fused tropo+strato ground sums of one sample; scratch gph >= 32 floats + 66 int2.
template <class Pt>
__device__ __forceinline__ void gf_sums(const Pt &s, int lane, float *gph, const int64_t *goff,
                                        const float *gdir, const float *gval, const float *st_chi,
                                        float aerosol_g, float &accw, float &st_acc,
                                        const float *tr_lut) {
    const int w = lane & 15;
    const float pmu = s.mu, pexd = s.exd, paey = fabsf(s.eyd);
    int2 *gl = (int2 *)(((unsigned long long)(gph + 32) + 7ull) &
                        ~7ull); // [k]: + node, [33+k]: - node; {li, f bits}
    for (int corner = 0; corner < 4; corner++) {
        int cc = s.cell[corner];
        const float swc = s.sw[corner];
        const int64_t je = goff[cc + 1];
        for (int64_t j0 = goff[cc]; j0 < je; j0 += 32) {
            int64_t j = j0 + lane;
            if (j < je) {
                float m0 = pmu * gdir[3 * j + 2] + pexd * gdir[3 * j], m1 = paey * gdir[3 * j + 1];
                float up = clip(m0 + m1, -1, 1), um = clip(m0 - m1, -1, 1);
                gph[lane] = (hg(up, aerosol_g) + hg(um, aerosol_g)) / 2.f;
                float xp = (clip(up, -1.f, 1.f) + 1.f) * (float)(STRATO_LUT_BINS / 2),
                      xm = (clip(um, -1.f, 1.f) + 1.f) * (float)(STRATO_LUT_BINS / 2);
                int lp = min((int)xp, STRATO_LUT_BINS - 1), lm = min((int)xm, STRATO_LUT_BINS - 1);
                gl[lane] = make_int2(lp, __float_as_int(xp - (float)lp));
                gl[33 + lane] = make_int2(lm, __float_as_int(xm - (float)lm));
            }
            __syncwarp();
            const int count = (int)((je - j0) < 32 ? (je - j0) : 32);
            const int2 *gs = gl + (lane < 16 ? 0 : 33);
            const float *gq = gval + j0 * FW + GW(w);
            int k = 0;
            for (; k + GFG <= count; k += GFG) {
                float a[GFG], b[GFG], f[GFG], g[GFG];
                float ta[GFG], tb[GFG];
                _Pragma("unroll") for (int q = 0; q < GFG; q++) {
                    const int2 e = gs[k + q];
                    f[q] = __int_as_float(e.y);
                    a[q] = 0.f;
                    b[q] = 0.f;
                    g[q] = 0.f;
                    if (w < TW) {
                        a[q] = st_chi[(33 + e.x) * FW + GW(w)];
                        b[q] = st_chi[(34 + e.x) * FW + GW(w)];
                    }
                    if constexpr (TransportPolicy::tropo_mie) {
                        ta[q] = 0.f;
                        tb[q] = 0.f;
                        if (w < TW) {
                            ta[q] = tr_lut[e.x * FW + GW(w)];
                            tb[q] = tr_lut[(e.x + 1) * FW + GW(w)];
                        }
                    }
                    if (lane < TW)
                        g[q] = gq[(k + q) * FW];
                }
                _Pragma("unroll") for (int q = 0; q < GFG; q++) {
                    float paired = 0.f;
                    if (w < TW)
                        paired = a[q] + f[q] * (b[q] - a[q]);
                    float minus = __shfl_down_sync(0xffffffff, paired, 16);
                    if constexpr (TransportPolicy::tropo_mie) {
                        // Same node index and fraction as the strato LUT
                        // (TROPO_LUT_BINS==STRATO_LUT_BINS): = tropo_phase(up/um).
                        float tpaired = 0.f;
                        if (w < TW)
                            tpaired = ta[q] + f[q] * (tb[q] - ta[q]);
                        float tminus = __shfl_down_sync(0xffffffff, tpaired, 16);
                        if (lane < TW) {
                            accw += (swc * ((tpaired + tminus) / 2.f)) * g[q];
                            float ph = (paired + minus) / 2.f;
                            st_acc += (swc * ph) * g[q];
                        }
                    } else {
                        if (lane < TW) {
                            accw += (swc * gph[k + q]) * g[q];
                            float ph = (paired + minus) / 2.f;
                            st_acc += (swc * ph) * g[q];
                        }
                    }
                }
            }
            for (; k < count; k++) {
                const int2 e = gs[k];
                const float fk = __int_as_float(e.y);
                float paired = 0.f, gk = 0.f;
                if (w < TW) {
                    const float ak = st_chi[(33 + e.x) * FW + GW(w)],
                                bk = st_chi[(34 + e.x) * FW + GW(w)];
                    paired = ak + fk * (bk - ak);
                }
                if (lane < TW)
                    gk = gq[k * FW];
                float minus = __shfl_down_sync(0xffffffff, paired, 16);
                if constexpr (TransportPolicy::tropo_mie) {
                    float tpaired = 0.f;
                    if (w < TW) {
                        const float tak = tr_lut[e.x * FW + GW(w)],
                                    tbk = tr_lut[(e.x + 1) * FW + GW(w)];
                        tpaired = tak + fk * (tbk - tak);
                    }
                    float tminus = __shfl_down_sync(0xffffffff, tpaired, 16);
                    if (lane < TW) {
                        accw += (swc * ((tpaired + tminus) / 2.f)) * gk;
                        float ph = (paired + minus) / 2.f;
                        st_acc += (swc * ph) * gk;
                    }
                } else {
                    if (lane < TW) {
                        accw += (swc * gph[k]) * gk;
                        float ph = (paired + minus) / 2.f;
                        st_acc += (swc * ph) * gk;
                    }
                }
            }
            __syncwarp();
        }
    }
}
#endif // !LUT_ONLY
