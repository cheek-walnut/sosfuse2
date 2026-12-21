// ---- Batched Simpson panels ----
// Each warp walks one segment at a time. Lanes first stage geometry, then
// integrate wavelengths. See numpy_reference.py::SimpsonPrefix for the scalar order.

#ifndef LUT_ONLY

// First and warm transport stage one extra panel from the last node to the edge.
// The slim consumer assigns these midpoints to the upper half of the warp.
static_assert(FAST_BATCH > 0 && FAST_BATCH + 1 <= 32, "E_PANEL_BATCH");
#ifdef FAST_VPROD_ON
static_assert(FAST_BATCH + 1 <= SampleLane::half_width, "E_SLIM_PANEL_BATCH");
static_assert(FAST_THREADS % 32 == 0, "E_FAST_WARPS");
#endif

struct EndpointProfiles {
    float start[NCOMP], end[NCOMP];
    float start_st, end_st;
};

// Lanes 0 and 1 evaluate the two edges. All lanes must enter the broadcasts,
// including lanes that have no wavelength in this specialization.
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

// Shared memory is laid out by Transport::bind_shared for first light and by
// sos_fast_slim for warm rays. Each panel stores the profiles at its midpoint.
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

// Node i closes panel i. Carry the last node across batches, and close
// the final panel in lane count only in the last batch of this segment.
__device__ __forceinline__ PanelBounds panel_bounds(const PathSegment &path, int lane, int count,
                                                    bool last, float node, float previous) {
    const float left = __shfl_up_sync(0xffffffffu, node, 1);
    return {lane == 0 ? previous : left, last && lane == count ? path.end() : node,
            lane < count + (last ? 1 : 0)};
}

// The lower half owns the running integral and left endpoint for each wavelength.
// The upper half starts at the even node, then hands its prefix back. Every lane
// returns its own prefix so the two attenuations can be evaluated independently.
struct PairedPrefix {
    float left = 0.f, integral = 0.f;

    // The slim path uses explicit FMAs. First light follows the launch's --fmad option.
    template <bool UseFma>
    static __device__ __forceinline__ float panel(float acc, float width6, float a, float b, float mid) {
        if constexpr (UseFma)
            return fmaf(width6, fmaf(4.f, mid, a + b), acc);
        return acc + width6 * ((a + b) + 4.f * mid);
    }

    template <bool UseFma>
    __device__ __forceinline__ float advance(int lane, const SampleLane &owner, float width6,
                                            float node, float midpoint) {
        constexpr int shift = SampleLane::half_width;
        const float even_node = __shfl_up_sync(0xffffffffu, node, shift);
        if (lane < TW)
            integral = panel<UseFma>(integral, width6, left, node, midpoint);
        const float even_prefix = __shfl_up_sync(0xffffffffu, integral, shift);
        float here = integral;
        if (lane >= shift && owner.active)
            here = panel<UseFma>(even_prefix, width6, even_node, node, midpoint);
        const float odd_prefix = __shfl_down_sync(0xffffffffu, here, shift);
        const float odd_node = __shfl_down_sync(0xffffffffu, node, shift);
        if (lane < TW) {
            integral = owner.odd ? odd_prefix : integral;
            left = owner.odd ? odd_node : node;
        }
        return here;
    }
};

// Preserve even-then-odd Kahan order. Adding zero at an odd tail would change
// the correction. The slim warm consumer instead reduces a batch at a time.
template <int Components>
__device__ __forceinline__ void accumulate_pair(int lane, const SampleLane &owner, const float *values,
                                               float *sum, float *correction) {
#pragma unroll
    for (int k = 0; k < Components; ++k) {
        const float odd = __shfl_down_sync(0xffffffffu, values[k], SampleLane::half_width);
        if (lane < TW) {
            kah(sum[k], correction[k], values[k]);
            if (owner.odd)
                kah(sum[k], correction[k], odd);
        }
    }
}

#endif // !LUT_ONLY
