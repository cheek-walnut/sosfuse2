// ---- Warm tensor interpolation ----
// Geometry lanes prepare the rotation and density at a node. Wavelength lanes
// then combine the four source tensors and adjust their trace in log space.
// Compare trace_accumulate and the warm source in numpy_reference.py.

#ifndef LUT_ONLY
#ifdef FAST_VPROD_ON

struct SlimGrid {
    int nh, nc;
    const float *h, *chi, *hr, *ha;

    template <class Profile>
    __device__ __forceinline__ void densities(SlimPoint &point, float height,
                                              const Profile &profile) const {
        const int ir = point.ir;
#ifdef LAYERED_AIR
        // The tensor rows carry no density. The emitting shell supplies it.
        point.dens[0] = point.dens[1] = support_value(height, profile.layer_air, true);
#else
        point.dens[0] = support_value(height, hr[ir], true);
        point.dens[1] = support_value(height, hr[ir + 1], true);
#endif
        if constexpr (TransportPolicy::combined_sh) {
            point.dens[2] = point.dens[3] = 0.f;
        } else {
            point.dens[2] = 0.5f * ha[ir];
            point.dens[3] = 0.5f * ha[ir + 1];
        }
    }
};

// Fold isotropic mixing into the linear map once for all wavelengths.
__device__ __forceinline__ void mix_slim(SlimPoint &point, const SlimFrame &frame, float mix) {
    const float isotropic = (1.f - mix) * (1.f / 3.f);
#pragma unroll
    for (int comp = 0; comp < 4; ++comp) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float &entry = point.T[4 * comp + k];
            entry = fmaf(mix, entry, k < 3 ? isotropic * frame.pu[comp] : 0.f);
        }
    }
#pragma unroll
    for (int k = 0; k < 4; ++k)
        point.trace[k] = (point.T[k] + point.T[4 + k]) + point.T[8 + k];
}

__device__ __forceinline__ float slim_dot(const float4 &row, const float *rm) {
    float value = row.x * rm[0];
    value = fmaf(row.y, rm[1], value);
    value = fmaf(row.z, rm[2], value);
    return fmaf(row.w, rm[3], value);
}

// Small direct queries read the solver source in place. Larger launches pack
// its four Rayleigh moments together for a single aligned load per wavelength.
__device__ __forceinline__ void slim_moments(const float *src, int cell, int w, float *rm) {
#if K_PHASE == 2 && !defined(SH_ANGLE_BINS)
#pragma unroll
    for (int k = 0; k < 4; ++k)
        rm[k] = src[((int64_t)cell * TransportPolicy::source_rows + k) * FW + w];
#else
    const int64_t slot = (int64_t)cell * FAST_WAVE_STRIDE + w;
    const float4 v = reinterpret_cast<const float4 *>(src)[slot];
    rm[0] = v.x;
    rm[1] = v.y;
    rm[2] = v.z;
    rm[3] = v.w;
#endif
}

__device__ __forceinline__ SlimSource shade_slim(const SlimPoint &point, const SlimFrame &frame,
                                                  const float *src, const float *aero, int w) {
    const float4 pu = *reinterpret_cast<const float4 *>(frame.pu);
    const float projector_trace = (pu.x + pu.y) + pu.z;
    const int4 ids = *reinterpret_cast<const int4 *>(point.cell);
    const int cells[4] = {ids.x, ids.y, ids.z, ids.w};
    const float4 sw = *reinterpret_cast<const float4 *>(point.sw);
    const float weights[4] = {sw.x, sw.y, sw.z, sw.w};
    const float4 density = *reinterpret_cast<const float4 *>(point.dens);
    const float4 trace = *reinterpret_cast<const float4 *>(point.trace);

    float weighted_rm[4] = {}, aerosol = 0.f;
    TraceBlend blend;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float air = c < 2 ? density.x : density.y;
        const float weight = air * weights[c];
        float rm[4];
        slim_moments(src, cells[c], w, rm);
#pragma unroll
        for (int k = 0; k < 4; ++k)
            weighted_rm[k] = fmaf(weight, rm[k], weighted_rm[k]);
        const float half = TransportPolicy::combined_sh ? 0.5f * aero[c]
                                                       : aero[c] * (c < 2 ? density.z : density.w);
        aerosol = fmaf(weights[c], half, aerosol);
        blend.add(fmaf(air, slim_dot(trace, rm), half * projector_trace), weights[c]);
    }

    const float projector[4] = {pu.x, pu.y, pu.z, pu.w};
    SlimSource result;
#pragma unroll
    for (int comp = 0; comp < 4; ++comp) {
        const float4 row = *reinterpret_cast<const float4 *>(point.T + 4 * comp);
        result.value[comp] = fmaf(aerosol, projector[comp], slim_dot(row, weighted_rm));
    }
    result.log_scale = blend.log_scale();
    return result;
}

#endif // FAST_VPROD_ON
#endif // !LUT_ONLY
