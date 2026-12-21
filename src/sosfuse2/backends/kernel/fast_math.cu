// ---- Fast warm profile and trace arithmetic ----
// sos_fast_slim uses a reciprocal profile and PTX exponentials with FASTMATH.
// Its other specialization uses ProfileParams from optical_depth.cu and the
// natural-log polynomials below. Trace compensation uses the matching base.

#ifndef LUT_ONLY
#ifdef FAST_VPROD_ON

#if SLIM_FASTMATH
struct FastProfileParams {
    float inv_height;
    const float *aer2;
    const float *table;
    int mask;
    float inv_air_surface;
    float st_center, inv_st_sigma, inv_st_norm;
};

__device__ __forceinline__ float fast_exp_neg(float x) {
    float v;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(v) : "f"(x * 1.4426950408889634f));
    return v;
}

__device__ __forceinline__ void profile_at(float h, const FastProfileParams &profile,
                                           float *prof, float &st_prof) {
    const bool ext_lower = outside_support(h, false);
    const bool ext_air = outside_support(h, true);
    const float x = profile_coordinate(h);
    const int idx = min((int)x, PROFILE_LAST);
    const float frac = x - (float)idx;
    if (ext_air) {
        prof[0] = 0.f;
    } else if (profile.mask & 1) {
        const float t0 = profile.table[idx * 3];
        prof[0] = fmaf(frac, profile.table[(idx + 1) * 3] - t0, t0);
    } else {
        prof[0] = fast_exp_neg(-h * 0.125f);
    }
    if (ext_lower) {
        prof[1] = 0.f;
        prof[2] = 0.f;
        prof[3] = 0.f;
        prof[4] = 0.f;
        st_prof = 0.f;
        return;
    }
    if constexpr (ProfilePolicy::two_layer)
        prof[1] = aerosol_two_layer(h, profile.aer2);
    else
        prof[1] = fast_exp_neg(-h * profile.inv_height);
    if (profile.mask & 2) {
        const float t1 = profile.table[idx * 3 + 1];
        prof[2] = fmaf(frac, profile.table[(idx + 1) * 3 + 1] - t1, t1);
    } else {
        prof[2] = fmaxf(0.f, fmaf(-fabsf(h - 25.f), 1.f / 15.f, 1.f));
    }
    {
        const float t2 = profile.table[idx * 3 + 2];
        prof[3] = fmaf(frac, profile.table[(idx + 1) * 3 + 2] - t2, t2);
    }
    const float q = prof[0] * profile.inv_air_surface;
    prof[4] = q * q;
    if constexpr (ProfilePolicy::strato) {
        const float st_t = (h - profile.st_center) * profile.inv_st_sigma;
        st_prof = fast_exp_neg(-0.5f * (st_t * st_t)) * profile.inv_st_norm;
    } else {
        st_prof = 0.f;
    }
}
#else
// FP32 natural log for normal positive inputs. Sampled host error peaked at 1.38 ULP.
__device__ __forceinline__ float slim_logf(float x) {
    const int bits = __float_as_int(x);
    const int adj = bits + 0x004afb0d;
    const int e = (adj >> 23) - 127;
    const float f = __int_as_float((adj & 0x007fffff) + 0x3f3504f3) - 1.f;
    float p = fmaf(0.0835455358f, f, -0.1413627267f);
    p = fmaf(p, f, 0.1498282552f);
    p = fmaf(p, f, -0.1659729034f);
    p = fmaf(p, f, 0.1995747238f);
    p = fmaf(p, f, -0.2500048280f);
    p = fmaf(p, f, 0.3333408237f);
    p = fmaf(p, f, -0.5000000596f);
    return fmaf((float)e, 0.6931471805599453f, fmaf(f * f, p, f));
}

// FP32 exponential for x in (-85, 0]. Sampled host error peaked at 1.28 ULP.
__device__ __forceinline__ float slim_expf_neg(float x) {
    const int k = (int)fmaf(x, 1.4426950408889634f, -0.5f);
    const float kf = (float)k;
    const float r = fmaf(-kf, 1.428606765330187e-6f, fmaf(-kf, 0.693145751953125f, x));
    float p = fmaf(0.0013942604f, r, 0.0083663929f);
    p = fmaf(p, r, 0.0416663177f);
    p = fmaf(p, r, 0.1666654050f);
    p = fmaf(p, r, 0.5f);
    const float er = fmaf(r * r, p, 1.f + r);
    return er * __int_as_float((k + 127) << 23);
}
#endif

// Homogeneous shells supply density per integration piece, even in a FASTMATH build.
__device__ __forceinline__ auto slim_profile(const ProfileParams &p) {
#ifdef LAYERED_AIR
    return p;
#elif SLIM_FASTMATH
    return FastProfileParams{1.f / p.height, p.aer2, p.table, p.mask, 1.f / p.air_surface,
                             p.st_center, 1.f / p.st_sigma, 1.f / p.st_norm};
#else
    return p;
#endif
}

#if SLIM_FASTMATH
// Keep the exponent separate so a small difference of large logs retains its precision.
struct SplitLog {
    float exponent, fraction;
    __device__ __forceinline__ explicit SplitLog(float value) {
        const int bits = __float_as_int(value);
        exponent = (float)((bits >> 23) - 127);
        fraction = __log2f(__int_as_float((bits & 0x007fffff) | 0x3f800000));
    }
};
#endif

// Scale the linearly interpolated tensor by the ratio of the geometric
// and arithmetic trace means. Only normal positive traces enter those means.
struct TraceBlend {
    float logs = 0.f, weight = 0.f, weighted_trace = 0.f;
#if SLIM_FASTMATH
    float exponents = 0.f;
#endif

    __device__ __forceinline__ void add(float trace, float sw) {
        if (!(trace >= TRACE_MIN))
            return;
#if SLIM_FASTMATH
        const SplitLog parts(trace);
        exponents = fmaf(sw, parts.exponent, exponents);
        logs = fmaf(sw, parts.fraction, logs);
#else
        logs = fmaf(sw, slim_logf(trace), logs);
#endif
        weight += sw;
        weighted_trace = fmaf(sw, trace, weighted_trace);
    }

    __device__ __forceinline__ float log_scale() const {
        if (!(weight > 0.f && weighted_trace >= TRACE_MIN))
            return 0.f;
        const float mean = weighted_trace / weight;
#if SLIM_FASTMATH
        const SplitLog parts(mean);
        return fmaf(-weight, parts.exponent, exponents) + fmaf(-weight, parts.fraction, logs);
#else
        return fmaf(-weight, slim_logf(mean), logs);
#endif
    }
};

struct SlimSource {
    float value[4] = {}, log_scale = 0.f;

    __device__ __forceinline__ void accumulate(float ds, float depth, float *sum) const {
#if SLIM_FASTMATH
        float transmission;
        asm("ex2.approx.ftz.f32 %0, %1;"
            : "=f"(transmission)
            : "f"(fmaf(-depth, 1.4426950408889634f, log_scale)));
        const float att = ds * transmission, scale = 1.f;
#else
        // Outside the polynomial's range, keep the two factors separate
        // so a small combined exponential cannot erase a normal contribution.
        const float exponent = log_scale - depth;
        float att, scale;
        if (exponent > -85.f && exponent <= 0.f) {
            att = ds * slim_expf_neg(exponent);
            scale = 1.f;
        } else {
            scale = expf(log_scale);
            att = ds * expf(-depth);
        }
#endif
#pragma unroll
        for (int k = 0; k < 4; ++k)
            sum[k] = fmaf(value[k] * scale, att, sum[k]);
    }
};

#endif // FAST_VPROD_ON
#endif // !LUT_ONLY
