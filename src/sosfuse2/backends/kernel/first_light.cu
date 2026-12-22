// FastFirst::trace_ray stages a batch of nodes per warp. FirstBatch consumes
// them singly for direct ground sums or in pairs for HG table reads.
// FirstWave::shade computes one wavelength in both paths.

#include "common/config.cuh"
#include "common/geometry.cuh"
#include "common/ground.cuh"
#include "common/harmonics.cuh"
#include "common/panels.cuh"
#include "common/policy.cuh"
#include "common/profiles.cuh"

// ============================================================================
// 1. Compact first-light sample record (176 B, 16-byte aligned)
// ============================================================================

struct __align__(16) FirstPoint {
    float T[16], sw[4];
    int cell[4];
    float prof[NCOMP], sc[NCOMP];
    float h, ds, mu, exd, eyd;
    int ir, lit;
    float st_prof, st_sc;  // occupy the two padding words even without STRATO
};
static_assert(sizeof(FirstPoint) == 176, "E_FIRSTPOINT_LAYOUT");

__device__ __noinline__ float point_first(FirstPoint &s, const float *p, const float *d,
                                          const float *B, const float *dl, const PathSegment &path,
                                          float gu, float gw, const float *hgrid, int nh,
                                          const float *chi, int nc, ProfileParams profile,
                                          const float *sun_h, int nsh, const float *sun_col,
                                          int nsx, const float *st_sun_col = nullptr,
                                          float table_scale = 0.f) {
    const PathPoint pt = path_point(p, d, path, gu);
    s.h = pt.h;
    s.ds = (2.f * path.length) * ((path.lower ? gu : 1.f - gu) * gw);
    float dot[3] = {};
    point_frame<true>(s, dot, pt, d, B, dl, hgrid, nh, chi, nc);
    point_profile(s, profile);
    if (table_scale > 0.f) {
        s.mu = atan2f(hypotf(dot[0], dot[1]), dot[2]) * table_scale;
        s.exd = atan2f(fabsf(dot[1]), dot[0]) * table_scale;
        s.eyd = 0.f;
    } else {
        s.mu = dot[2];
        s.exd = dot[0];
        s.eyd = dot[1];
    }
    s.lit = path.lit(pt.x);
    if (s.lit)
        solar_columns(s, pt, sun_h, nsh, sun_col, nsx, st_sun_col);
    return pt.x;
}

// ============================================================================
// 2. Ground Henyey-Greenstein angular B-spline tables (HG_ANGLE_BINS)
// ============================================================================

#if defined(FAST_FIRST) && defined(HG_ANGLE_BINS) && !defined(TROPO_MIE)
#define HG_TABLE_ON
constexpr int HG_NODES = HG_ANGLE_BINS + 5;

struct HgPhase {
    float tropo;
    PhaseKnot plus, minus;

    template <bool WithStrato>
    __device__ __forceinline__ void prepare(float up, float um, float g) {
        tropo = .5f * (hg(up, g) + hg(um, g));
        if constexpr (WithStrato) {
            plus = PhaseKnot::locate(up, STRATO_LUT_BINS);
            minus = PhaseKnot::locate(um, STRATO_LUT_BINS);
        }
    }

    template <bool WithStrato>
    __device__ __forceinline__ HgPhase broadcast(int slot) const {
        const int base = threadIdx.x & 16;
        const unsigned mask = base ? 0xffff0000u : 0x0000ffffu;
        const int src = base + slot;
        HgPhase phase{};
        phase.tropo = __shfl_sync(mask, tropo, src);
        if constexpr (WithStrato) {
            phase.plus.index = __shfl_sync(mask, plus.index, src);
            phase.plus.fraction = __shfl_sync(mask, plus.fraction, src);
            phase.minus.index = __shfl_sync(mask, minus.index, src);
            phase.minus.fraction = __shfl_sync(mask, minus.fraction, src);
        }
        return phase;
    }
};

template <bool WithStrato, class Value>
__device__ __forceinline__ void build_hg_table(const int *owners, const int64_t *off,
                                               const float *dirs, const float *val,
                                               const float *st_chi, float g, Value *table) {
    const int c = blockIdx.x, ti = blockIdx.y;
    constexpr int rows = FAST_THREADS / FAST_WAVE_STRIDE;
    const int pi = blockIdx.z * rows + threadIdx.x / FAST_WAVE_STRIDE;
    const int w = threadIdx.x % FAST_WAVE_STRIDE;
    if (pi >= HG_NODES)
        return;
    float st, ct, sp, cp;
    sincosf((ti - 2) * ((float)PI / HG_ANGLE_BINS), &st, &ct);
    sincosf((pi - 2) * ((float)PI / HG_ANGLE_BINS), &sp, &cp);
    const float ex = st * cp, ey = fabsf(st * sp);
    const int cell = owners[c];
    const int64_t end = off[cell + 1];
    constexpr int batch = FAST_WAVE_STRIDE == 16 ? 16 : 1;
    float2 sum{};
    for (int64_t j0 = off[cell]; j0 < end; j0 += batch) {
        const int count = (int)min((int64_t)batch, end - j0);
        HgPhase local{};
        if (w < count) {
            const float *d = dirs + 3 * (j0 + w);
            const float a = ct * d[2] + ex * d[0], b = ey * d[1];
            local.prepare<WithStrato>(clip(a + b, -1.f, 1.f), clip(a - b, -1.f, 1.f), g);
        }
        for (int k = 0; k < count; ++k) {
            HgPhase phase = local;
            if constexpr (batch > 1)
                phase = local.broadcast<WithStrato>(k);
            if (w < FW) {
                const float v = val[(j0 + k) * FW + w];
                sum.x = fmaf(phase.tropo, v, sum.x);
                if constexpr (WithStrato) {
                    const float *lut = st_chi + 33 * FW;
                    const float mie = .5f * (phase.plus.read(lut, w) + phase.minus.read(lut, w));
                    sum.y = fmaf(mie, v, sum.y);
                }
            }
        }
    }
    if (w < FW) {
        const int index = ((c * HG_NODES + ti) * HG_NODES + pi) * FAST_WAVE_STRIDE + w;
        if constexpr (WithStrato)
            table[index] = sum;
        else
            table[index] = sum.x;
    }
}

__device__ __forceinline__ float hg_forward(float sample, float prev, float u) {
    return (6.f * sample - prev) * u;
}
__device__ __forceinline__ float2 hg_forward(float2 sample, float2 prev, float u) {
    return {hg_forward(sample.x, prev.x, u), hg_forward(sample.y, prev.y, u)};
}
__device__ __forceinline__ float hg_backward(float sample, float next, float u) {
    return sample - u * next;
}
__device__ __forceinline__ float2 hg_backward(float2 sample, float2 next, float u) {
    return {hg_backward(sample.x, next.x, u), hg_backward(sample.y, next.y, u)};
}
__device__ __forceinline__ float hg_add(float w, float v, float sum) {
    return fmaf(w, v, sum);
}
__device__ __forceinline__ float2 hg_add(float w, float2 v, float2 sum) {
    return {fmaf(w, v.x, sum.x), fmaf(w, v.y, sum.y)};
}

template <int Stride, class Value>
__device__ __forceinline__ void hg_filter_line(Value *line, const float *u) {
    Value prev = line[0];
    for (int i = 1; i < HG_NODES - 1; ++i) {
        prev = hg_forward(line[i * Stride], prev, u[i]);
        line[i * Stride] = prev;
    }
    Value next = line[(HG_NODES - 1) * Stride];
    for (int i = HG_NODES - 2; i >= 1; --i) {
        next = hg_backward(line[i * Stride], next, u[i]);
        line[i * Stride] = next;
    }
}

template <class Value>
__device__ __forceinline__ void hg_prefilter(int n_cells, Value *table) {
    const int c = blockIdx.x;
    if (c >= n_cells)
        return;
    __shared__ float u[HG_NODES];
    if (threadIdx.x == 0) {
        u[0] = 0.f;
        for (int i = 1; i < HG_NODES - 1; ++i)
            u[i] = 1.f / (4.f - u[i - 1]);
    }
    __syncthreads();
    constexpr int pitch = HG_NODES * FAST_WAVE_STRIDE;
    const int line = threadIdx.x / FAST_WAVE_STRIDE, w = threadIdx.x % FAST_WAVE_STRIDE;
    const int step = blockDim.x / FAST_WAVE_STRIDE;
    Value *cell = table + (int64_t)c * HG_NODES * pitch + w;
    if (w < FW)
        for (int i = line; i < HG_NODES; i += step)
            hg_filter_line<FAST_WAVE_STRIDE>(cell + i * pitch, u);
    __syncthreads();  // Finish filtering rows before reading columns.
    if (w < FW)
        for (int i = line; i < HG_NODES; i += step)
            hg_filter_line<pitch>(cell + i * FAST_WAVE_STRIDE, u);
}

struct HgSpline {
    int knot;
    float w[4];
    __device__ __forceinline__ explicit HgSpline(float angle) {
        knot = min(HG_ANGLE_BINS - 1, max(0, (int)angle));
        const float t = clip(angle - (float)knot, 0.f, 1.f);
        const float om = 1.f - t;
        const float t2 = t * t, t3 = t2 * t;
        w[0] = (1.f / 6.f) * (om * om * om);
        w[1] = (1.f / 6.f) * (3.f * t3 - 6.f * t2 + 4.f);
        w[2] = (1.f / 6.f) * (-3.f * t3 + 3.f * t2 + 3.f * t + 1.f);
        w[3] = (1.f / 6.f) * t3;
    }
};

template <class Value>
__device__ __forceinline__ Value ground_hg_at(const Value *const *cells, const FirstPoint &pt,
                                              int w) {
    const HgSpline theta(pt.mu), phi(pt.exd);
    const int start = ((theta.knot + 1) * HG_NODES + phi.knot + 1) * FAST_WAVE_STRIDE + w;
    const int4 ids = *reinterpret_cast<const int4 *>(pt.cell);
    const float4 weights = *reinterpret_cast<const float4 *>(pt.sw);
    const int corner[4] = {ids.x, ids.y, ids.z, ids.w};
    const float sw[4] = {weights.x, weights.y, weights.z, weights.w};
    Value sum{};
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const Value *table = cells[corner[c]];
        if (!table)
            continue;
        Value value{};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            Value azimuth{};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const Value sample = table[start + (j * HG_NODES + i) * FAST_WAVE_STRIDE];
                azimuth = hg_add(phi.w[i], sample, azimuth);
            }
            value = hg_add(theta.w[j], azimuth, value);
        }
        sum = hg_add(sw[c], value, sum);
    }
    return sum;
}

extern "C" __global__ void hg_direction_table(const int *owners, const int64_t *off,
                                              const float *dirs, const float *val, float g,
                                              float *table) {
    build_hg_table<false>(owners, off, dirs, val, nullptr, g, table);
}

extern "C" __global__ void hg_bspline_prefilter(int n_cells, float *table) {
    hg_prefilter(n_cells, table);
}

#ifdef STRATO
extern "C" __global__ void hg_strato_direction_table(const int *owners, const int64_t *off,
                                                     const float *dirs, const float *val,
                                                     const float *st_chi, float g, float2 *table) {
    build_hg_table<true>(owners, off, dirs, val, st_chi, g, table);
}

extern "C" __global__ void hg_strato_bspline_prefilter(int n_cells, float2 *table) {
    hg_prefilter(n_cells, table);
}
#endif // STRATO
#endif // FAST_FIRST && HG_ANGLE_BINS && !TROPO_MIE

// ============================================================================
// 3. Fast first-light ray integrator (self-contained, independent of Transport)
// ============================================================================

struct FirstGround {
    float tropo = 0.f, strato = 0.f;
};

__device__ __forceinline__ bool scatters_ground(const FirstPoint &point) {
    if constexpr (ProfilePolicy::strato) {
        const int bits = __float_as_int(point.prof[1]) | __float_as_int(point.st_prof);
        return (bits & 0x7fffffff) != 0;
    }
    return point.prof[1] != 0.f;
}

struct FastFirstInputs {
    int cells = 0, nh = 0, nc = 0, nq = 0, nsh = 0, nsx = 0;
    const int64_t *cell_off = nullptr;
    const float *starts = nullptr, *targets = nullptr, *dirs = nullptr;
    const uint32_t *edge_off = nullptr;
    const PathEdge *edges = nullptr;
    const RayGeometry *ray_geometry = nullptr;
    const uint16_t *lower = nullptr;
    const float *gu = nullptr, *gw = nullptr;
    const float *h = nullptr, *chi = nullptr;
    const float *ext = nullptr, *asca = nullptr;
    const float *sun_h = nullptr, *sun_col = nullptr;
    const float *gm = nullptr;
    const int64_t *goff = nullptr;
    const float *gdir = nullptr, *gval = nullptr;
    float height = 0.f, aerosol_g = 0.f, mix = 0.f;
    float *query = nullptr;
    const float *st_ext = nullptr, *st_sca = nullptr, *st_chi = nullptr, *st_sun_col = nullptr;
    float st_center = 0.f, st_sigma = 0.f, st_norm = 0.f;
    const float *profile_table = nullptr;
    int profile_mask = 0;
    float air_surface = 0.f;
    float *ray_rads = nullptr;
    int *ray_sync = nullptr;
};

__device__ __forceinline__ FirstGround first_ground_sum(const FastFirstInputs &in,
                                                        const FirstPoint &point, int lane,
                                                        float *scratch) {
    FirstGround light;
    if (!scatters_ground(point))
        return light;
    if constexpr (ProfilePolicy::strato)
        gf_sums(point, lane, scratch, in.goff, in.gdir, in.gval, in.st_chi, in.aerosol_g,
                light.tropo, light.strato, in.asca + FW);
    else
        light.tropo = tropo_ground_sum<true>(point, in.goff, in.gdir, in.gval, in.asca + FW,
                                             in.aerosol_g, lane, scratch);
    return light;
}

#ifdef HG_TABLE_ON
__device__ __forceinline__ FirstGround first_ground_table(const FastFirstInputs &in,
                                                          const FirstPoint &point, int w) {
    if (!scatters_ground(point))
        return {};
    if constexpr (ProfilePolicy::strato) {
        const float2 pair = ground_hg_at(reinterpret_cast<const float2 *const *>(in.gval), point, w);
        return {pair.x, pair.y};
    }
    return {ground_hg_at(reinterpret_cast<const float *const *>(in.gval), point, w), 0.f};
}
#endif

// Per-lane spectral constants cached for the whole ray.
struct FirstWave {
    float ext[NCOMP] = {};
    float scattering = 0.f, phase = 0.f;
    float st_ext = 0.f, st_sca = 0.f, st_phase = 0.f;
    const RayFrame &basis;

    __device__ __forceinline__ FirstWave(const FastFirstInputs &in, const RayFrame &frame,
                                         float cosine, int w)
        : basis(frame) {
        if (w >= FW)
            return;
#pragma unroll
        for (int k = 0; k < NCOMP; ++k)
            ext[k] = in.ext[k * FW + w];
        scattering = in.asca[w];
        if constexpr (ProfilePolicy::tropo_mie)
            phase = tropo_phase(cosine, w, in.asca + FW);
        else
            phase = hg(cosine, in.aerosol_g);
        if constexpr (ProfilePolicy::strato) {
            st_ext = in.st_ext[w];
            st_sca = in.st_sca[w];
            st_phase = mie_phase(cosine, w, in.st_chi);
        }
    }

    __device__ __forceinline__ float extinction(const float *values, float strato) const {
        float result = 0.f;
#pragma unroll
        for (int k = 0; k < NCOMP; ++k)
            result += values[k] * ext[k];
        if constexpr (ProfilePolicy::strato)
            result += strato * st_ext;
        return result;
    }

    template <class Point>
    __device__ __forceinline__ float extinction(const Point &point) const {
        return extinction(point.prof, point_strato_prof(point));
    }

    __device__ __forceinline__ void shade(const FastFirstInputs &in, const FirstPoint &point, int w,
                                          const FirstGround &ground, float *value) const {
        float sun = 0.f;
        if (point.lit)
            sun = expf(-extinction(point.sc, point_strato_sc(point)));
        const float beam = (point.prof[1] * scattering) * (sun * phase + ground.tropo);
        const float ray = (sun * point.prof[0]) * ext[0];
        float strato_beam = 0.f;
        if constexpr (ProfilePolicy::strato)
            strato_beam = (point_strato_prof(point) * st_sca) * (sun * st_phase + ground.strato);
        first_source(value, basis.pu, basis.direct, in.mix, ray, beam, strato_beam);

        const float4 weights = *(const float4 *)point.sw;
        const float sw[4] = {weights.x, weights.y, weights.z, weights.w};
        const int4 ids = *(const int4 *)point.cell;
        const int cells[4] = {ids.x, ids.y, ids.z, ids.w};
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            float rm[4];
#pragma unroll
            for (int k = 0; k < 4; ++k)
                rm[k] = in.gm[((int64_t)cells[c] * 4 + k) * FW + w];
            const float trace = (rm[0] + rm[1]) + rm[2];
#pragma unroll
            for (int component = 0; component < 4; ++component) {
                const float4 row = *(const float4 *)(point.T + 4 * component);
                float rot = 0.f;
                rot += row.x * rm[0];
                rot += row.y * rm[1];
                rot += row.z * rm[2];
                rot += row.w * rm[3];
                const float tensor =
                    point.prof[0] *
                    (in.mix * rot + ((1.f - in.mix) / 3.f * trace) * basis.pu[component]);
                value[component] += sw[c] * tensor;
            }
        }
    }
};

// Every lane enters consume. Only the lower half keeps the compensated sum.
struct FirstBatch {
    const FastFirstInputs &in;
    const FirstWave &wave;
    const FirstPoint *fpts;
    const PanelSample *first_panels;
    float *ground_phase;
    int lane;

    __device__ __forceinline__ float angle_scale() const {
#ifdef HG_TABLE_ON
        if (!in.goff)
            return HG_ANGLE_BINS / (float)PI;
#endif
        return 0.f;
    }

#ifdef HG_TABLE_ON
    __device__ __forceinline__ void consume_pairs(int count, float segment_tau, PairedPrefix &prefix,
                                                  float *lane_rad, float *lane_rc) const {
        const int w = lane % SampleLane::half_width;
        for (int i = 0; i < count; i += 2) {
            const auto owner = SampleLane::paired(lane, i, count);
            const FirstPoint &point = fpts[owner.sample];
            const PanelSample &mid = first_panels[owner.sample];
            float value[4] = {}, node_ext = 0.f, mid_ext = 0.f;
            if (owner.active) {
                const auto ground = first_ground_table(in, point, w);
                wave.shade(in, point, w, ground, value);
                node_ext = wave.extinction(point);
                mid_ext = wave.extinction(mid);
            }
            const float here = prefix.advance<false>(lane, owner, mid.width6, node_ext, mid_ext);
            if (owner.active) {
                const float attenuation = point.ds * expf(-(segment_tau + here));
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    value[k] *= attenuation;
            }
            accumulate_pair<4>(lane, owner, value, lane_rad, lane_rc);
        }
    }
#endif

    __device__ __forceinline__ void consume(int count, float segment_tau, PairedPrefix &prefix,
                                            float *lane_rad, float *lane_rc) const {
#ifdef HG_TABLE_ON
        if (!in.goff)
            return consume_pairs(count, segment_tau, prefix, lane_rad, lane_rc);
#endif
        // The direct ground sum needs every lane on the same node.
        for (int i = 0; i < count; ++i) {
            const FirstPoint &point = fpts[i];
            const auto ground = first_ground_sum(in, point, lane, ground_phase);
            if (lane < FW) {
                float value[4];
                wave.shade(in, point, lane, ground, value);
                const PanelSample &mid = first_panels[i];
                const float node_ext = wave.extinction(point);
                prefix.integral = PairedPrefix::panel<false>(prefix.integral, mid.width6,
                                                            prefix.left, node_ext, wave.extinction(mid));
                prefix.left = node_ext;
                const float attenuation = point.ds * expf(-(segment_tau + prefix.integral));
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    kah(lane_rad[k], lane_rc[k], value[k] * attenuation);
            }
        }
    }
};

struct FastFirst : FastFirstInputs {
    int tid = 0, lane = 0, warp = 0, nwarps = 0;
    ProfileParams profile{};
    FirstPoint *fpts = nullptr;
    PanelSample *first_panels = nullptr;
    float *ground_phase = nullptr;
    RayFrame *frame = nullptr;
    float *fB = nullptr;

    // Partition dynamic shared memory to match FastTransport.shared_bytes(role='first').
    __device__ __forceinline__ ProjectionSum *bind_shared(float *shared) {
        SharedStorage storage{reinterpret_cast<unsigned char *>(shared), warp, nwarps};
        ProjectionSum *ground = storage.array<ProjectionSum>(FW);
        fpts = storage.per_warp<FirstPoint>(FAST_BATCH);
        first_panels = storage.per_warp<PanelSample>(FAST_BATCH + 1);
        ground_phase = storage.per_warp<float>(ProfilePolicy::strato ? 168 : 32);
        frame = storage.per_warp<RayFrame>(1);
        fB = storage.per_warp<float>(12);
        return ground;
    }

    __device__ __forceinline__ void trace_ray(int cell, int64_t ray, int64_t ray_lo) {
        const float *p = starts + 5 * (int64_t)cell, *target = targets + 9 * cell,
                    *d = dirs + 3 * ray;
        if (lane == 0) {
            for (int k = 0; k < 9; ++k)
                fB[k] = target[k];
            frame->project(target, d, fB);
        }
        __syncwarp();
        const int w = lane % SampleLane::half_width;
        const FirstWave wave(*this, *frame, d[2], w);
        const FirstBatch batch{*this, wave, fpts, first_panels, ground_phase, lane};
        const float table_scale = batch.angle_scale();
        const float gu_l = (lane < nq && nq <= 32) ? gu[lane] : 0.f;
        const float gw_l = (lane < nq && nq <= 32) ? gw[lane] : 0.f;
        float lane_rad[4] = {}, lane_rc[4] = {};
        float tau_lane = 0.f, tc_lane = 0.f;
        const uint32_t sb = edge_off[ray], se_idx = edge_off[ray + 1];
        for (uint32_t seg = sb; seg + 1 < se_idx; ++seg) {
            const float length = fabsf(edges[seg].signed_length);
            if (length <= 1e-8f)
                continue;
            const bool low = (lower[ray] >> (seg - sb)) & 1;
            const PathSegment path = path_segment(p, ray_geometry[ray], edges + seg, low);
            float previous = path.start();
            PairedPrefix prefix;
            float end_extinction = 0.f;
            const auto ends = endpoint_profiles(path, profile, lane);
            if (lane < FW) {
                prefix.left = wave.extinction(ends.start, ends.start_st);
                end_extinction = wave.extinction(ends.end, ends.end_st);
            }
            const float segment_tau =
                __shfl_up_sync(0xffffffffu, tau_lane - tc_lane, SampleLane::half_width);
            for (int start = 0; start < nq; start += FAST_BATCH) {
                const int count = min(FAST_BATCH, nq - start);
                const bool last = start + count == nq;
                __syncwarp();  // All lanes must finish reading the previous batch.
                const auto node =
                    quadrature_node(start + lane, nq, lane < count, gu, gw, gu_l, gw_l);
                float t = 0.f;
                if (lane < count)
                    t = point_first(fpts[lane], p, d, fB, frame->dl, path, node.u, node.w, h, nh,
                                    chi, nc, profile, sun_h, nsh, sun_col, nsx, st_sun_col,
                                    table_scale);
                const auto bounds = panel_bounds(path, lane, count, last, t, previous);
                if (bounds.active) {
                    float mid[NCOMP], strato = 0.f;
                    profile_at(path.height(bounds.midpoint()), profile, mid, strato);
                    first_panels[lane].store(mid, strato);
                    first_panels[lane].width6 = path.width(bounds.left, bounds.right) / 6.f;
                }
                previous = __shfl_sync(0xffffffffu, t, count - 1);
                __syncwarp();  // Wavelength lanes can now read the staged points and midpoints.
                batch.consume(count, segment_tau, prefix, lane_rad, lane_rc);
                if (last && lane < FW) {
                    const PanelSample &tail = first_panels[count];
                    prefix.integral = PairedPrefix::panel<false>(
                        prefix.integral, tail.width6, prefix.left, end_extinction,
                        wave.extinction(tail));
                    kah(tau_lane, tc_lane, prefix.integral);
                }
            }
        }
        if (lane < FW) {
            float *output = K_PHASE == 2 ? query : ray_rads;
            float4 *dst = (float4 *)(output + (ray - ray_lo) * (4 * FW) + 4 * lane);
            *dst = make_float4(lane_rad[0], lane_rad[1], lane_rad[2], lane_rad[3]);
        }
    }

    __device__ __forceinline__ void run() {
        profile = ProfileParams{height,      sun_h + nsh, profile_table, profile_mask,
                                air_surface, st_center,   st_sigma,      st_norm};
        const int block_cell = blockIdx.x;
        if (block_cell >= cells)
            return;
        tid = threadIdx.x;
        lane = tid & 31;
        warp = tid >> 5;
        nwarps = blockDim.x >> 5;
        extern __shared__ float4 shared_vectors[];
        bind_shared((float *)shared_vectors);
        if constexpr (K_PHASE == 2) {
            for (int64_t ray = cell_off[block_cell] + warp; ray < cell_off[block_cell + 1];
                 ray += nwarps) {
                trace_ray(block_cell, ray, 0);
                __syncwarp();  // Lane 0 overwrites fB and frame for the next ray.
            }
            return;
        }
        // Phase 0: rays are claimed from the shared queue and projected later by fl_project.
        const int64_t ray_lo = cell_off[0], ray_hi = cell_off[cells];
        int limit = 0;
        if constexpr (TransportPolicy::ray_limit)
            limit = ray_sync[1 + cells];
        for (;;) {
            int q = 0;
            if (lane == 0)
                q = atomicAdd(ray_sync, 1);
            q = __shfl_sync(0xffffffffu, q, 0);
            if ((TransportPolicy::ray_limit && q >= limit) || ray_lo + q >= ray_hi)
                break;
            const int64_t ray = ray_lo + q;
            const int owner = cell_for_ray(cell_off, cells, ray);
            trace_ray(owner, ray, ray_lo);
            __syncwarp();  // A shuffle does not order shared memory: lane 0 overwrites fB and frame.
        }
    }
};

#ifdef FAST_FIRST
// Same launch ABI as fused_transport.cu::sos_fused so callers and try_kernel.py stay unchanged.
extern "C" __global__ void SOS_LAUNCH_BOUNDS sos_fused(
    int cells, int nh, int nc, int nq, int nsh, int nsx, int first_arg, int phase_arg,
    int boundary_arg, const int64_t *cell_off, const float *starts, const float *targets,
    const float *dirs, const float *weights, const uint32_t *edge_off, const PathEdge *edges,
    const uint16_t *lower, const int32_t *end_j, const float *end_f, const float *end_col,
    const uint8_t *hits, const float *gu, const float *gw, const float *aa, const float *bb,
    const float *dd, const float *h, const float *chi, const float *hr, const float *ha,
    const float *ext, const float *asca, const float *sun_h, const float *sun_col, const float *gm,
    const int64_t *goff, const float *gdir, const float *gval, float height, float aerosol_g,
    float mix, float albedo, const float *src, const float *boundary, float *moments, float *flux,
    float *query,
    const float *src_sh,
#ifdef STRATO
    const float *st_ext, const float *st_sca, const float *st_chi, const float *st_density,
    const float *st_sun_col, const float *st_end_col, float st_center, float st_sigma, float st_norm,
#endif
    const float *profile_table, int profile_mask, float air_surface, float *moment_error,
    const RayGeometry *ray_geometry
#ifdef FL_SPLIT_ON
    , float *ray_rads, int *ray_sync
#endif
) {
    (void)first_arg; (void)phase_arg; (void)boundary_arg; (void)weights;
    (void)end_j; (void)end_f; (void)end_col; (void)hits;
    (void)aa; (void)bb; (void)dd; (void)hr; (void)ha;
    (void)albedo; (void)src; (void)boundary; (void)moments; (void)flux;
    (void)src_sh; (void)moment_error;
#ifdef STRATO
    (void)st_density; (void)st_end_col;
#endif
    FastFirst job;
    job.cells = cells;
    job.nh = nh;
    job.nc = nc;
    job.nq = nq;
    job.nsh = nsh;
    job.nsx = nsx;
    job.cell_off = cell_off;
    job.starts = starts;
    job.targets = targets;
    job.dirs = dirs;
    job.edge_off = edge_off;
    job.edges = edges;
    job.ray_geometry = ray_geometry;
    job.lower = lower;
    job.gu = gu;
    job.gw = gw;
    job.h = h;
    job.chi = chi;
    job.ext = ext;
    job.asca = asca;
    job.sun_h = sun_h;
    job.sun_col = sun_col;
    job.gm = gm;
    job.goff = goff;
    job.gdir = gdir;
    job.gval = gval;
    job.height = height;
    job.aerosol_g = aerosol_g;
    job.mix = mix;
    job.query = query;
#ifdef STRATO
    job.st_ext = st_ext;
    job.st_sca = st_sca;
    job.st_chi = st_chi;
    job.st_sun_col = st_sun_col;
    job.st_center = st_center;
    job.st_sigma = st_sigma;
    job.st_norm = st_norm;
#endif
    job.profile_table = profile_table;
    job.profile_mask = profile_mask;
    job.air_surface = air_surface;
#ifdef FL_SPLIT_ON
    job.ray_rads = ray_rads;
    job.ray_sync = ray_sync;
#endif
    job.run();
}
#endif // FAST_FIRST
