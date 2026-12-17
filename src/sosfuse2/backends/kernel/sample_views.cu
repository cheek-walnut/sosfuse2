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
struct SampleLane {
    int wave, sample;
    bool active, odd;
    __device__ __forceinline__ SampleLane(int lane, int step, int batch_end)
        : wave(TransportPolicy::slim_rays ? lane & 15 : lane), sample(step), active(wave < TW),
          odd(step + 1 < batch_end) {
        if constexpr (TransportPolicy::slim_rays) {
            const int half = lane >> 4;
            sample = half && odd ? step + 1 : step;
            active = active && (half == 0 || odd);
        }
    }
};
#endif // !LUT_ONLY
