// ---- Sample views ----
// Read PointData, WarmPoint and PointM2 before changing these accessors.
// Views expose the fields used by corner shading without duplicating point records.
// SampleLane assigns work to the lanes of a warp for the selected transport policy.

#ifndef LUT_ONLY

template <bool Condition, class Then, class Else> struct SelectType {
    using type = Then;
};
template <class Then, class Else> struct SelectType<false, Then, Else> {
    using type = Else;
};

template <class Record> struct FullSampleView {
    const Record &sample;
    __device__ __forceinline__ explicit FullSampleView(const Record &s) : sample(s) {}
    __device__ __forceinline__ int ir() const {
        return sample.ir;
    }
    __device__ __forceinline__ float height() const {
        return sample.h;
    }
    __device__ __forceinline__ int cell(int c) const {
        return sample.cell[c];
    }
    __device__ __forceinline__ float weight(int c) const {
        return sample.sw[c];
    }
    __device__ __forceinline__ float rotate(int component, const float *rm) const {
        float rot = 0.f;
        for (int k = 0; k < 4; ++k)
            rot += sample.T[4 * component + k] * rm[k];
        return rot;
    }
};
template <class Compact> struct CompactSampleViewBase {
    const Compact &sample;
    const float4 t0, t1, t2, t3, weights;
    const int4 cells;
    const int radial;
    __device__ __forceinline__ explicit CompactSampleViewBase(const Compact &q)
        : sample(q), t0(*(const float4 *)q.T), t1(*(const float4 *)(q.T + 4)),
          t2(*(const float4 *)(q.T + 8)), t3(*(const float4 *)(q.T + 12)),
          weights(*(const float4 *)q.sw), cells(*(const int4 *)q.cell), radial(q.ir) {}
    __device__ __forceinline__ int ir() const {
        return radial;
    }
    __device__ __forceinline__ float height() const {
        return sample.h;
    }
    __device__ __forceinline__ int cell(int c) const {
        return c == 0 ? cells.x : c == 1 ? cells.y : c == 2 ? cells.z : cells.w;
    }
    __device__ __forceinline__ float weight(int c) const {
        return c == 0 ? weights.x : c == 1 ? weights.y : c == 2 ? weights.z : weights.w;
    }
    __device__ __forceinline__ float rotate(int component, const float *rm) const {
        // component is unrolled; four scalar multiply/adds keep their original order.
        float rot = 0.f;
        rot += (component == 0   ? t0.x
                : component == 1 ? t1.x
                : component == 2 ? t2.x
                                 : t3.x) *
               rm[0];
        rot += (component == 0   ? t0.y
                : component == 1 ? t1.y
                : component == 2 ? t2.y
                                 : t3.y) *
               rm[1];
        rot += (component == 0   ? t0.z
                : component == 1 ? t1.z
                : component == 2 ? t2.z
                                 : t3.z) *
               rm[2];
        rot += (component == 0   ? t0.w
                : component == 1 ? t1.w
                : component == 2 ? t2.w
                                 : t3.w) *
               rm[3];
        return rot;
    }
};
using CompactSampleView = CompactSampleViewBase<PointM2>;
using WarmSampleView = CompactSampleViewBase<WarmPoint>;

// One vote per height. Direct transport uses the union of the aerosol
// layers. The fused path can also use separate masks for its two SH planes.
struct LayerMask {
    unsigned long long lo, hi;

    __device__ __forceinline__ bool contains(int ir) const {
        return layer_live(lo, hi, ir);
    }

    static __device__ __forceinline__ LayerMask from_grid(int nh, int lane, const float *air,
                                                           const float *density,
                                                           const float *extra = nullptr) {
        if constexpr (FW == 1) {
            return {~0ull, ~0ull};
        } else {
            if (nh > 128)
                return {~0ull, ~0ull};
            unsigned long long words[4];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int i = lane + 32 * b;
                bool above_cutoff = false;
                if (i < nh) {
                    const float cutoff = SKIP_TAU * air[i];
                    above_cutoff = density[i] > cutoff || (extra && extra[i] > cutoff);
                }
                words[b] = __ballot_sync(0xffffffffu, above_cutoff);
            }
            return {words[0] | (words[1] << 32), words[2] | (words[3] << 32)};
        }
    }
};

// A half warp owns all wavelengths of one node. On an odd tail the upper
// lanes still take part in shuffles and address the valid (even) node.
struct SampleLane {
    static constexpr int half_width = 16;
    int wave, sample;
    bool active, odd;

    static __device__ __forceinline__ SampleLane paired(int lane, int step, int end) {
        const bool upper = lane >= half_width;
        const int w = lane % half_width;
        const bool has_odd = step + 1 < end;
        return {w, upper && has_odd ? step + 1 : step, w < TW && (!upper || has_odd), has_odd};
    }

    static __device__ __forceinline__ SampleLane for_step(int lane, int step, int end) {
        if constexpr (TransportPolicy::slim_rays)
            return paired(lane, step, end);
        return {lane, step, lane < TW, step + 1 < end};
    }
};
static_assert(TW <= SampleLane::half_width, "E_SAMPLE_LANES");
#endif // !LUT_ONLY
