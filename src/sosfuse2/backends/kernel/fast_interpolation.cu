// ---- Angular interpolation for warm rays ----
// The producer in fast_transport.cu stores one spline table per visited cell.
// A geometry lane resolves the four addresses once. Each wavelength lane then
// interpolates the same stencil with unit-stride loads across wavelengths.

#ifndef LUT_ONLY
#ifdef FAST_VPROD_ON
#ifdef SH_ANGLE_BINS
struct __align__(16) ShRowPtr2 {
    const float *a, *b;
};

struct ShSpline {
    int knot;
    float w[4];
    __device__ explicit ShSpline(float angle) {
#if SH_SPLINE_TAPS == 3
        const float a = clip(angle, 0.f, (float)SH_ANGLE_BINS);
        knot = min(SH_ANGLE_BINS, (int)(a + 0.5f));
        const float d = a - (float)knot;
        const float hm = 0.5f - d, hp = 0.5f + d;
        w[0] = 0.5f * hm * hm;
        w[1] = fmaf(-d, d, 0.75f);
        w[2] = 0.5f * hp * hp;
        w[3] = 0.f;
#else
        static_assert(SH_SPLINE_TAPS == 4, "E_SH_SPLINE_TAPS");
        knot = min(SH_ANGLE_BINS - 1, max(0, (int)angle));
        const float t = clip(angle - knot, 0.f, 1.f), u = 1.f - t;
        w[0] = u * u * u / 6.f;
        w[1] = (4.f + t * t * (3.f * t - 6.f)) / 6.f;
        w[2] = (4.f + u * u * (3.f * u - 6.f)) / 6.f;
        w[3] = t * t * t / 6.f;
#endif
    }
};

// One geometry lane locates four source rows for interpolation by the wavelength lanes.
struct __align__(16) ShFootprint {
    const float *row[4];
    float phi_w[4];
};

#if K_PHASE == 2
// A missing corner in a partially visited pair contributes zero at every wavelength.
static __device__ const float sh_zero_stencil[((SH_SPLINE_TAPS - 1) * SH_NODES + SH_SPLINE_TAPS) * FAST_WAVE_STRIDE] = {};
#endif

__device__ __forceinline__ void sh_footprint(ShFootprint &out, const SlimPoint &pt, float node_h,
                                             const float *const *cells, int theta_knot, float angle) {
    const ShSpline phi(angle);
    const int offset = (theta_knot * SH_NODES + phi.knot) * FAST_WAVE_STRIDE;
    const bool out_sup = outside_support(node_h, false);
#if K_PHASE == 2
    // Only queries filter individual cells. Keep empty pairs null so the consumer skips them.
#pragma unroll
    for (int c = 0; c < 4; c += 2) {
        const float *a = out_sup ? nullptr : cells[pt.cell[c]];
        const float *b = out_sup ? nullptr : cells[pt.cell[c + 1]];
        const float *missing = (a || b) ? sh_zero_stencil : nullptr;
        out.row[c] = a ? a + offset : missing;
        out.row[c + 1] = b ? b + offset : missing;
    }
#else
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float *table = out_sup ? nullptr : cells[pt.cell[c]];
        out.row[c] = table ? table + offset : nullptr;
    }
#endif
    out.phi_w[0] = phi.w[0];
    out.phi_w[1] = phi.w[1];
    out.phi_w[2] = phi.w[2];
    out.phi_w[3] = phi.w[3];
}

__device__ __forceinline__ float sh_spline_row(const float *__restrict__ row, int w,
                                                const float4 &th_w, const float4 &pw) {
#if SH_SPLINE_TAPS == 3
    const float *r0 = row + w;
    float az0 = fmaf(pw.z, r0[2 * FAST_WAVE_STRIDE], fmaf(pw.y, r0[FAST_WAVE_STRIDE], pw.x * r0[0]));
    const float *r1 = r0 + SH_NODES * FAST_WAVE_STRIDE;
    float az1 = fmaf(pw.z, r1[2 * FAST_WAVE_STRIDE], fmaf(pw.y, r1[FAST_WAVE_STRIDE], pw.x * r1[0]));
    const float *r2 = r1 + SH_NODES * FAST_WAVE_STRIDE;
    float az2 = fmaf(pw.z, r2[2 * FAST_WAVE_STRIDE], fmaf(pw.y, r2[FAST_WAVE_STRIDE], pw.x * r2[0]));
    return fmaf(th_w.z, az2, fmaf(th_w.y, az1, th_w.x * az0));
#else
    const float theta[] = {th_w.x, th_w.y, th_w.z, th_w.w};
    float value = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float *r = row + j * (SH_NODES * FAST_WAVE_STRIDE) + w;
        float az = pw.x * r[0];
        az = fmaf(pw.y, r[FAST_WAVE_STRIDE], az);
        az = fmaf(pw.z, r[2 * FAST_WAVE_STRIDE], az);
        az = fmaf(pw.w, r[3 * FAST_WAVE_STRIDE], az);
        value = fmaf(theta[j], az, value);
    }
    return value;
#endif
}

__device__ __forceinline__ void sh_corners(const ShFootprint &fp, const float4 &theta, int w,
                                            float *values) {
    const ShRowPtr2 low = *reinterpret_cast<const ShRowPtr2 *>(fp.row);
    const ShRowPtr2 high = *reinterpret_cast<const ShRowPtr2 *>(fp.row + 2);
    if (!low.a && !high.a)
        return;
    const float4 phi = *reinterpret_cast<const float4 *>(fp.phi_w);
    if (low.a) {
        values[0] = sh_spline_row(low.a, w, theta, phi);
        values[1] = sh_spline_row(low.b, w, theta, phi);
    }
    if (high.a) {
        values[2] = sh_spline_row(high.a, w, theta, phi);
        values[3] = sh_spline_row(high.b, w, theta, phi);
    }
}

#endif // SH_ANGLE_BINS
#endif // FAST_VPROD_ON
#endif // !LUT_ONLY
