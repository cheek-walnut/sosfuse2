// General and KSPLIT transport. Start at Transport::run for block scheduling.
// trace_ray follows one ray through integrate_segments and integrate_piece.
// consume_sample combines the source, four corners and attenuation at one node.
// The fast paths have their own entry points in first_light.cu and fast_warm.cu.

#include "common/config.cuh"
#include "common/geometry.cuh"
#include "common/ground.cuh"
#include "common/harmonics.cuh"
#include "common/panels.cuh"
#include "common/polarization.cuh"
#include "common/policy.cuh"
#include "common/profiles.cuh"

// ============================================================================
// 1. Sample views and KSPLIT column records
// ============================================================================

template <bool Condition, class Then, class Else> struct SelectType {
    using type = Then;
};
template <class Then, class Else> struct SelectType<false, Then, Else> {
    using type = Else;
};

template <class Record> struct FullSampleView {
    const Record &sample;
    __device__ __forceinline__ explicit FullSampleView(const Record &s) : sample(s) {}
    __device__ __forceinline__ int ir() const { return sample.ir; }
    __device__ __forceinline__ float height() const { return sample.h; }
    __device__ __forceinline__ int cell(int c) const { return sample.cell[c]; }
    __device__ __forceinline__ float weight(int c) const { return sample.sw[c]; }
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
    __device__ __forceinline__ int ir() const { return radial; }
    __device__ __forceinline__ float height() const { return sample.h; }
    __device__ __forceinline__ int cell(int c) const {
        return c == 0 ? cells.x : c == 1 ? cells.y : c == 2 ? cells.z : cells.w;
    }
    __device__ __forceinline__ float weight(int c) const {
        return c == 0 ? weights.x : c == 1 ? weights.y : c == 2 ? weights.z : weights.w;
    }
    __device__ __forceinline__ float rotate(int component, const float *rm) const {
        float rot = 0.f;
        rot += (component == 0 ? t0.x : component == 1 ? t1.x : component == 2 ? t2.x : t3.x) * rm[0];
        rot += (component == 0 ? t0.y : component == 1 ? t1.y : component == 2 ? t2.y : t3.y) * rm[1];
        rot += (component == 0 ? t0.z : component == 1 ? t1.z : component == 2 ? t2.z : t3.z) * rm[2];
        rot += (component == 0 ? t0.w : component == 1 ? t1.w : component == 2 ? t2.w : t3.w) * rm[3];
        return rot;
    }
};
using CompactSampleView = CompactSampleViewBase<PointM2>;
using WarmSampleView = CompactSampleViewBase<WarmPoint>;

// One KSPLIT quadrature point: 5 separable columns + stratosphere column (24 B).
struct ColumnRecord {
    static constexpr int header_words = 16;
    static constexpr int strato_slot = NCOMP;
    static constexpr int width = strato_slot + 1;

    static __device__ __forceinline__ ColumnRecord *rows(float *query) {
        return reinterpret_cast<ColumnRecord *>(query + header_words);
    }
    __device__ __forceinline__ void write_basis(int wave, float mid) {
        if (wave < width)
            values[wave] = mid;
    }
    __device__ __forceinline__ float component(int k) const { return values[k]; }
    __device__ __forceinline__ float stratosphere() const { return values[strato_slot]; }
    __device__ __forceinline__ void preload_from(const ColumnRecord &row) {
#pragma unroll
        for (int k = 0; k < width; ++k)
            values[k] = row.values[k];
    }

  private:
    float values[width];
};

template <class Record>
__device__ __forceinline__ void
evaluate_point(Record &s, const float *p, const float *d, const float *B, const float *dl, float st,
               const PathSegment &path, float u, float w, const float *h, int nh, const float *chi,
               int nc, const ProfileParams &profile, const float *sun_h, int nsh,
               const float *sun_col, int nsx, bool first, const float *st_sun_col = nullptr) {
    if constexpr (TransportPolicy::slim_rays && TransportPolicy::batched_points)
        point_m2(s, p, d, B, dl, path, u, w, h, nh, chi, nc);
    else
        point(s, p, d, B, dl, st, path, u, w, h, nh, chi, nc, profile, sun_h, nsh, sun_col, nsx,
              first, st_sun_col);
}

// ============================================================================
// 2. Launch inputs and per-thread state
// ============================================================================

struct TransportInputs {
    int cells = 0, nh = 0, nc = 0, nq = 0, nsh = 0, nsx = 0;
    int first_arg = 0, phase_arg = 0, boundary_arg = 0;
    const int64_t *cell_off = nullptr;
    const float *starts = nullptr, *targets = nullptr, *dirs = nullptr, *weights = nullptr;
    const uint32_t *edge_off = nullptr;
    const PathEdge *edges = nullptr;
    const RayGeometry *ray_geometry = nullptr;
    const uint16_t *lower = nullptr;
    const int32_t *end_j = nullptr;
    const float *end_f = nullptr, *end_col = nullptr;
    const uint8_t *hits = nullptr;
    const float *gu = nullptr, *gw = nullptr;
    const float *aa = nullptr, *bb = nullptr, *dd = nullptr;
    const float *h = nullptr, *chi = nullptr, *hr = nullptr, *ha = nullptr;
    const float *ext = nullptr, *asca = nullptr;
    const float *sun_h = nullptr, *sun_col = nullptr, *gm = nullptr;
    const int64_t *goff = nullptr;
    const float *gdir = nullptr, *gval = nullptr;
    float height = 0, aerosol_g = 0, mix = 0, albedo = 0;
    const float *src = nullptr, *boundary = nullptr;
    float *moments = nullptr, *moment_error = nullptr, *flux = nullptr, *query = nullptr;
    float *slim_aero = nullptr;
    int2 *vp_records = nullptr;
    float *slim_dump = nullptr;
    const float *src_sh = nullptr;
    const float *st_ext = nullptr, *st_sca = nullptr, *st_chi = nullptr;
    const float *st_density = nullptr, *st_sun_col = nullptr, *st_end_col = nullptr;
    float st_center = 0, st_sigma = 0, st_norm = 0;
    const float *profile_table = nullptr;
    int profile_mask = 0;
    float air_surface = 0;
    const int *cell_order = nullptr;
    float *split_scratch = nullptr;
    ProjectionSum *split_flux = nullptr;
    int *split_count = nullptr;
#ifdef EXP_SECTION_CLOCKS
    unsigned long long *section_clocks = nullptr;
#endif
    float *ray_rads = nullptr;
    int *ray_sync = nullptr;
#ifdef AEROSOL_POL
    // [layer, degree - 2, wave], [angle], [layer, angle, wave] and [cell, E mode, wave]
    int pol_nodes = 0;
    const float *pol_beta = nullptr, *pol_angles = nullptr, *pol_p12 = nullptr, *pol_ground = nullptr;
#endif
};

template <class Record = Sample> struct Transport : TransportInputs {
    static constexpr int first = K_FIRST, phase = K_PHASE, with_boundary = K_BOUNDARY;
    int tid = 0, lane = 0, warp = 0, nwarps = 0;
    ProfileParams profile{};
    ExtinctionParams optics{};
    int sinv_mode = 0;
    ColumnRecord *column_rows = nullptr;
    int64_t slim_base = 0;
    LayerMask live_a{~0ull, ~0ull}, live_s{~0ull, ~0ull};
#ifdef EXP_SECTION_CLOCKS
    unsigned long long section_cycles[8] = {}, section_begin = 0, total_begin = 0;
#endif
    Record *samples = nullptr;
    RayFrame *frame = nullptr;
#ifdef AEROSOL_POL
    PolScratch *pol = nullptr;  // this warp's row
#endif
    float *ground_phase = nullptr;
    float *cell_B = nullptr, *warm_cm = nullptr, *warm_c32 = nullptr;
    using PtBatch = typename SelectType<
        TransportPolicy::slim_rays, PointM2,
        typename SelectType<TransportPolicy::compact_warm, WarmPoint, PointData>::type>::type;
    PtBatch *pts = nullptr;
    struct RayOrder {
        unsigned char key[256], permutation[256];
    };
    RayOrder *order = nullptr;

    struct GroundLookup {
        float a, b, f, value;
    };

    struct RayState {
        const float *p, *d, *B;
        float *y, *rad, *rc, *cd;
        float global_st, pu_r[4];
        float lane_rad[4] = {}, lane_rc[4] = {}, lane_val[4], lane_log, lane_wg, lane_am;
        float ray_ext[NCOMP] = {}, ray_st_ext = 0.f;
        float cache[4][FW] = {}, scache[4][FW];
        int tags[4] = {-1, -1, -1, -1};
        float tau_lane = 0.f, tc_lane = 0.f;
        float sp_t = 0.f, sp_b = 0.f, sp_acc = 0.f;
        float sunphase, strato_sunphase = 0.f;
        float gu_l = 0.f, gw_l = 0.f;
        float lane_mp[NCOMP] = {}, lane_mp_st = 0.f, lane_dt = 0.f;
    };

    struct SampleScratch {
        float paired[4] = {};
        float aero[4] = {}, rm[4][4] = {};
        ColumnRecord column{};
        float air[2] = {}, strato[2] = {};
    };

    struct SharedViews {
        int nm;
        float *acc, *error;
        ProjectionSum *ground;
        float *Y, *rads, *err, *cosdest;
    };

    __device__ __forceinline__ void run() {
        profile = ProfileParams{height,      sun_h + nsh, profile_table, profile_mask,
                                air_surface, st_center,   st_sigma,      st_norm};
        optics = ExtinctionParams{profile, ext, st_ext};
        if constexpr (TransportPolicy::column_records) {
            if constexpr (TransportPolicy::slim_rays)
                sinv_mode = 2;
            else
                sinv_mode = (!first && phase != 2) ? ((const int *)query)[0] : 0;
            column_rows = ColumnRecord::rows(query);
            slim_base = ((const int64_t *)query)[2];
        }
        int cell = blockIdx.x, split_part = 0;
        if (!select_cell(cell, split_part))
            return;
        tid = threadIdx.x;
        lane = tid & 31;
        warp = tid >> 5;
        nwarps = blockDim.x >> 5;
        initialize_layers();
#ifdef EXP_SECTION_CLOCKS
        if (lane == 0)
            total_begin = clock64();
#endif
        extern __shared__ float4 shared_vectors[];
        const SharedViews memory = bind_shared(cell, split_part, (float *)shared_vectors);
        initialize_outputs(cell, memory);
        if constexpr (TransportPolicy::split_rays)
            trace_queued_rays(memory);
        else
            trace_cell_rays(cell, split_part, memory);
        finish_cell(cell, split_part, memory);
#ifdef EXP_SECTION_CLOCKS
        if (lane == 0) {
            section_cycles[7] = clock64() - total_begin;
            int64_t slot = (((int64_t)cell * (FW / TW) + (int)blockIdx.y) * nwarps + warp) * 8;
            for (int k = 0; k < 8; k++)
                section_clocks[slot + k] = section_cycles[k];
        }
#endif
    }

    // ---- Ray integration ----

    __device__ __forceinline__ void trace_ray(int cell, int64_t ray, const float *p,
                                              const float *target, const float *B, float *y,
                                              float *rad, float *rc, float *cd) {
        (void)cell;
        RayState r;
        r.p = p;
        r.B = B;
        r.y = y;
        r.rad = rad;
        r.rc = rc;
        r.cd = cd;
        r.d = dirs + 3 * ray;
        if (lane == 0) {
            frame->global_st = hypotf(r.d[0], r.d[1]);
            frame->project(target, r.d, B);
        }
        SECTION_SYNC(__syncwarp());
#ifdef AEROSOL_POL
        if constexpr (K_PHASE == 0 && !TransportPolicy::split_rays) {
            pol->projection.prepare(pol->ray, r.d, target, lane);
        } else {
            if (lane == 0) {
                pol->ray.set(r.d, target);
                if constexpr (first)
                    pol->ray.locate(r.d, pol_angles, pol_nodes);
            }
            __syncwarp();
        }
#endif
        r.global_st = frame->global_st;
        r.pu_r[0] = frame->pu[0];
        r.pu_r[1] = frame->pu[1];
        r.pu_r[2] = frame->pu[2];
        r.pu_r[3] = frame->pu[3];
        SECTION_BEGIN()
        if constexpr ((!TransportPolicy::split_rays || !K_FIRST) && !TransportPolicy::slim_rays &&
                      !(TransportPolicy::ground_fused && K_PHASE == 2)) {
            sh_basis(r.d[2], r.global_st, lane, r.y, aa, bb, dd);
        }
        SECTION_END(2)
        if (lane == 0) {
            if constexpr (!TransportPolicy::split_rays)
                projection_cosines(r.cd, r.d[0], r.global_st);
            for (int k = 0; k < 4 * FW; k++) {
                r.rad[k] = 0;
                if constexpr (!TransportPolicy::compact_warm)
                    r.rc[k] = 0;
            }
        }
        SECTION_SYNC(__syncwarp());

        if constexpr (TransportPolicy::preload) {
            const int rw = TransportPolicy::slim_rays ? lane & 15 : lane;
            if (rw < FW) {
                for (int k = 0; k < NCOMP; ++k)
                    r.ray_ext[k] = ext[k * FW + rw];
                r.ray_st_ext = st_ext[rw];
            }
        }
        if constexpr (first)
            r.sunphase = hg(r.d[2], aerosol_g);
        if constexpr (TransportPolicy::strato)
            if (first && lane < FW)
                r.strato_sunphase = mie_phase(r.d[2], lane, st_chi);
        if (lane < nq && nq <= 32) {
            r.gu_l = gu[lane];
            r.gw_l = gw[lane];
        }
        integrate_segments(r, ray);
        if constexpr (TransportPolicy::warm) {
            if (lane < FW) {
#pragma unroll
                for (int k = 0; k < 4; k++)
                    r.rad[4 * lane + k] = r.lane_rad[k];
            }
            __syncwarp();
        }
        boundary_and_query(ray, frame->pu, r.rad);

        if constexpr (TransportPolicy::column_records && TransportPolicy::ray_dump) {
            if (phase != 2) {
                __syncwarp();
                float *dump_ = slim_dump + (ray - ((const int64_t *)query)[5]) * 4 * FW;
                for (int k = lane; k < 4 * FW; k += 32)
                    dump_[k] = r.rad[k];
            }
        }
    }

    __device__ __forceinline__ void integrate_segments(RayState &r, int64_t ray) {
        const RaySegments segments{r.p,   r.d,          ray_geometry[ray], edges,
                                   edge_off[ray], edge_off[ray + 1], lower + ray};
        segments.visit(profile, first, lane, [&](uint32_t seg, const PathSegment &path) {
            if constexpr (TransportPolicy::layered_air)
                optics.profile = profile;
            integrate_piece(r, ray, seg, path);
        });
    }

    __device__ __forceinline__ void integrate_piece(RayState &r, int64_t ray, uint32_t seg,
                                                    const PathSegment &path) {
        r.sp_t = path.start();
        r.sp_acc = 0.f;
        if constexpr (TransportPolicy::compact_warm) {
            const auto ends = endpoint_profiles(path, profile, lane);
            float end_beta = 0.f;
            if (lane < FW) {
                r.sp_b = extinction_at(ends.start, ends.start_st, optics, lane);
                end_beta = extinction_at(ends.end, ends.end_st, optics, lane);
            }
            constexpr int capacity = TransportPolicy::batch_size;
            for (int step0 = 0; step0 < nq; step0 += capacity)
                integrate_warm_batch(r, ray, seg, path, step0, min(capacity, nq - step0), end_beta);
        } else {
            const bool integrate_depth = lane < FW && !TransportPolicy::producer && sinv_mode != 2;
            if (integrate_depth)
                r.sp_b = beta_at(path, r.sp_t, optics, lane);
            constexpr int capacity =
                TransportPolicy::batched_points ? TransportPolicy::batch_size : 1;
            for (int step0 = 0; step0 < nq; step0 += capacity) {
                const int nb = min(capacity, nq - step0);
                integrate_batch(r, ray, seg, path, step0, nb);
            }
            if (integrate_depth) {
                const float end = path.end();
                const float end_beta = beta_at(path, end, optics, lane);
                r.sp_acc += simpson_piece(path, r.sp_t, end, r.sp_b, end_beta, optics, lane);
                kah(r.tau_lane, r.tc_lane, r.sp_acc);
            }
        }
    }

    __device__ __forceinline__ void integrate_warm_batch(RayState &r, int64_t ray, uint32_t seg,
                                                         const PathSegment &path, int step0, int nb,
                                                         float end_beta) {
        __syncwarp();
        const NodeWeights node =
            quadrature_node(step0 + lane, nq, lane < nb, gu, gw, r.gu_l, r.gw_l);
        float tk = 0.f;
        if (lane < nb)
            tk = point_warm(pts[lane], r.p, r.d, r.B, frame->dl, r.global_st, path, node.u, node.w,
                            h, nh, chi, nc, profile);
        const bool is_last = step0 + nb == nq;
        const auto panel = panel_bounds(path, lane, nb, is_last, tk, r.sp_t);
        if (panel.active) {
            profile_at(path.height(panel.midpoint()), profile, r.lane_mp, r.lane_mp_st);
            r.lane_dt = path.width(panel.left, panel.right) / 6.f;
        }
        r.sp_t = __shfl_sync(0xffffffffu, tk, nb - 1);
        __syncwarp();
        for (int step = step0; step < step0 + nb; step++) {
            const auto ownership = SampleLane::for_step<TransportPolicy::slim_rays>(lane, step, step0 + nb);
            auto view = sample_view(pts, nullptr, step0, ownership.sample);
            consume_sample(r, ray, seg, step, step0, path, node, ownership, view);
        }
        if (is_last) {
            float mp_end[NCOMP];
#pragma unroll
            for (int k = 0; k < NCOMP; ++k)
                mp_end[k] = __shfl_sync(0xffffffffu, r.lane_mp[k], nb);
            const float mp_end_st = __shfl_sync(0xffffffffu, r.lane_mp_st, nb);
            const float dt6_end = __shfl_sync(0xffffffffu, r.lane_dt, nb);
            if (lane < FW) {
                const float bm_end = extinction_at(mp_end, mp_end_st, optics, lane);
                r.sp_acc += dt6_end * ((r.sp_b + end_beta) + 4.f * bm_end);
                kah(r.tau_lane, r.tc_lane, r.sp_acc);
            }
        }
    }

    __device__ __forceinline__ void integrate_batch(RayState &r, int64_t ray, uint32_t seg,
                                                    const PathSegment &path, int step0, int nb) {
        if constexpr (TransportPolicy::batched_points) {
            __syncwarp();  // All lanes must finish reading the previous batch.
            const NodeWeights node =
                quadrature_node(step0 + lane, nq, lane < nb, gu, gw, r.gu_l, r.gw_l);
            if (lane < nb)
                evaluate_point(pts[lane], r.p, r.d, r.B, frame->dl, r.global_st, path,
                               node.u, node.w, h, nh, chi, nc, profile, sun_h, nsh, sun_col,
                               nsx, first, st_sun_col);
            __syncwarp();
        }
        for (int step = step0; step < step0 + nb; step += TransportPolicy::sample_stride) {
            SECTION_BEGIN()
            const auto ownership =
                SampleLane::for_step<TransportPolicy::slim_rays>(lane, step, step0 + nb);
            // samples[warp] is about to change. Only slimray reads its batch in place.
            if constexpr (!(TransportPolicy::batched_points && TransportPolicy::slim_rays))
                __syncwarp();
            auto view = sample_view(pts, samples + warp, step0, ownership.sample);
            const NodeWeights node = quadrature_node(step, nq, true, gu, gw, r.gu_l, r.gw_l);
            if constexpr (!TransportPolicy::batched_points) {
                if (lane == 0)
                    evaluate_point(samples[warp], r.p, r.d, r.B, frame->dl, r.global_st,
                                   path, node.u, node.w, h, nh, chi, nc, profile, sun_h,
                                   nsh, sun_col, nsx, first, st_sun_col);
            }
            SECTION_END(0)
            consume_sample(r, ray, seg, step, step0, path, node, ownership, view);
        }
    }

    template <class View>
    __device__ __forceinline__ void consume_sample(RayState &r, int64_t ray, uint32_t seg, int step,
                                                   int step0, const PathSegment &path,
                                                   const NodeWeights &node,
                                                   const SampleLane &ownership, const View &view) {
        SampleScratch scratch;
        if constexpr (TransportPolicy::compact_warm) {
            initialize_source(r, ownership);
            shade_corners(r, scratch, ray, seg, step, ownership, view);
            attenuate_sample(r, scratch, ray, seg, step, step0, path, node, ownership, view);
        } else {
            Record &s = samples[warp];
            SECTION_SYNC(__syncwarp());
            SECTION_BEGIN_IF(first)
            first_light_ground(s, r.y);
            SECTION_END_IF(1, first)
            if constexpr (TransportPolicy::warm || TransportPolicy::strato) {
                SECTION_SYNC(__syncwarp());
            }
            SECTION_BEGIN()
            initialize_source(r, ownership);
            SECTION_END(3)
            SECTION_SYNC(__syncwarp());
            SECTION_BEGIN()
            shade_corners(r, scratch, ray, seg, step, ownership, view);
            SECTION_END(3)
            SECTION_SYNC(__syncwarp());
#ifdef AEROSOL_POL
            shade_polarization(r, ownership);
#endif
            SECTION_BEGIN()
            attenuate_sample(r, scratch, ray, seg, step, step0, path, node, ownership, view);
            SECTION_END(4)
            if constexpr (!TransportPolicy::warm) {
                SECTION_SYNC(__syncwarp());
                if (lane < (phase == 1 ? 3 : 4)) {
#pragma unroll
                    for (int w = 0; w < FW; w++)
                        kah(r.rad[4 * w + lane], r.rc[4 * w + lane], s.val[w][lane] * s.att[w]);
                }
                SECTION_SYNC(__syncwarp());
            }
        }
    }

    // ---- Record accessors & sample views ----

    __device__ __forceinline__ ColumnRecord &column_record(uint32_t seg, int64_t ray,
                                                           int step) const {
        return column_rows[(int64_t)(seg - ray) * nq + step];
    }

    __device__ __forceinline__ float *aerosol_record(uint32_t seg, int64_t ray, int step,
                                                     int corner) const {
        return slim_aero + ((((int64_t)(seg - ray) * nq + step - slim_base) * 4 + corner) * AERO_W);
    }

    __device__ __forceinline__ CompactSampleView sample_view(PointM2 *batch, Record *, int step0,
                                                             int sample) {
        return CompactSampleView(batch[sample - step0]);
    }

    __device__ __forceinline__ WarmSampleView sample_view(WarmPoint *batch, Record *, int step0,
                                                          int sample) {
        return WarmSampleView(batch[sample - step0]);
    }

    __device__ __forceinline__ FullSampleView<Record> sample_view(PointData *batch, Record *s,
                                                                  int step0, int sample) {
        if constexpr (TransportPolicy::batched_points) {
            const int *source = (const int *)&batch[sample - step0];
            int *dest = (int *)static_cast<PointData *>(s);
            for (int k = lane; k < (int)(sizeof(PointData) / 4); k += 32)
                dest[k] = source[k];
        }
        return FullSampleView<Record>(*s);
    }

    // ---- Ground and boundary contributions ----

    __device__ __forceinline__ GroundLookup ground_lookup(int64_t j, float mu, float exd, float aey,
                                                          float d0, float d1, float d2) const {
        GroundLookup result{};
        const int w = lane & 15;
        if (w < FW) {
            const float m0 = mu * d2 + exd * d0, m1 = aey * d1;
            const auto node = PhaseKnot::locate(lane < 16 ? m0 + m1 : m0 - m1, STRATO_LUT_BINS);
            result.a = st_chi[(33 + node.index) * FW + w];
            result.b = st_chi[(34 + node.index) * FW + w];
            result.f = node.fraction;
        }
        if (lane < FW)
            result.value = gval[j * FW + lane];
        return result;
    }

    __device__ __forceinline__ void tropo_ground(Record &s) {
        const float sum = tropo_ground_sum<false>(s, goff, gdir, gval, asca + FW, aerosol_g, lane,
                                                  ground_phase);
        if (lane < FW)
            s.c32[0][lane] = sum;
        __syncwarp();
    }

    __device__ __forceinline__ void strato_ground(Record &s) {
        const int w = lane & 15;
        float st_acc = 0.f;
        const float pmu = s.mu, pexd = s.exd, paey = fabsf(s.eyd);
        for (int corner = 0; corner < 4; corner++) {
            const int cc = s.cell[corner];
            const float swc = s.sw[corner];
            int64_t j = goff[cc], je = goff[cc + 1];
            GroundLookup current{};
            float d0 = 0.f, d1 = 0.f, d2 = 0.f;
            if (j < je)
                current = ground_lookup(j, pmu, pexd, paey, gdir[3 * j], gdir[3 * j + 1],
                                        gdir[3 * j + 2]);
            if (j + 1 < je) {
                d0 = gdir[3 * (j + 1)];
                d1 = gdir[3 * (j + 1) + 1];
                d2 = gdir[3 * (j + 1) + 2];
            }
            for (; j < je; j++) {
                const float a = current.a, b = current.b, f = current.f, gvj = current.value;
                if (j + 1 < je)
                    current = ground_lookup(j + 1, pmu, pexd, paey, d0, d1, d2);
                if (j + 2 < je) {
                    d0 = gdir[3 * (j + 2)];
                    d1 = gdir[3 * (j + 2) + 1];
                    d2 = gdir[3 * (j + 2) + 2];
                }
                float paired = 0.f;
                if (w < FW)
                    paired = a + f * (b - a);
                const float minus = __shfl_down_sync(0xffffffff, paired, 16);
                if (lane < FW)
                    st_acc += (swc * ((paired + minus) / 2.f)) * gvj;
            }
        }
        if (lane < FW)
            s.st_c32[0][lane] = st_acc;
        __syncwarp();
    }

    __device__ __forceinline__ void fused_ground(Record &s, float *y) {
        float accw = 0.f, st_acc = 0.f;
#ifdef GROUND_SH_L
        ground_sh_sums(s, lane, goff, gdir, gval, accw, st_acc);
#else
        float *scratch = (TransportPolicy::split_rays || phase == 2) ? y : ground_phase;
        gf_sums(s, lane, scratch, goff, gdir, gval, st_chi, aerosol_g, accw, st_acc, asca + FW);
#endif
        if (lane < FW) {
            s.c32[0][lane] = accw;
            if constexpr (TransportPolicy::strato)
                s.st_c32[0][lane] = st_acc;
        }
        __syncwarp();
    }

    __device__ __forceinline__ void first_light_ground(Record &s, float *y) {
        if constexpr (first) {
            if constexpr (TransportPolicy::ground_fused)
                fused_ground(s, y);
            else {
                tropo_ground(s);
                if constexpr (TransportPolicy::strato)
                    strato_ground(s);
            }
        }
    }

    __device__ __forceinline__ void boundary_and_query(int64_t ray, const float *pu, float *rad) {
        if (lane == 0 && !TransportPolicy::no_output && with_boundary) {
            const int j = end_j[ray];
            const float f = end_f[ray];
            for (int w = 0; w < FW; w++) {
                float e = (1.f - f) * (float)boundary[j * FW + w];
                e += f * (float)boundary[(j + 1) * FW + w];
                float od = 0;
                for (int k = 0; k < NCOMP; k++)
                    od += end_col[NCOMP * ray + k] * ext[k * FW + w];
                if constexpr (TransportPolicy::strato)
                    od += st_end_col[ray] * st_ext[w];
                e *= expf(-od) * (float)hits[ray];
                for (int k = 0; k < (phase == 1 ? 3 : 4); k++)
                    rad[4 * w + k] += (e * pu[k]) / 2.f;
            }
        }
        if (phase == 2) {
            SECTION_SYNC(__syncwarp());
            for (int k = lane; k < 4 * FW; k += 32)
                query[ray * 4 * FW + k] = rad[k];
        }
    }

    // ---- Corner shading & SH cache reuse ----

    template <int Dst, int Src, class View>
    __device__ __forceinline__ void reuse_neighbor(RayState &r, const View &view) const {
        if constexpr (TransportPolicy::compact_warm) {
            const int target = view.cell(Dst);
            if (r.tags[Src] != target)
                return;
#pragma unroll
            for (int w = 0; w < FW; ++w)
                r.cache[Dst][w] = r.cache[Src][w];
            if constexpr (SH_L == 32) {
                if (lane == 0) {
#pragma unroll
                    for (int w = 0; w < FW; ++w)
                        warm_c32[Dst * FW + w] = warm_c32[Src * FW + w];
                }
            }
            r.tags[Dst] = target;
        } else {
            reuse_corner<Dst, Src>(samples[warp], r.cache, r.scache, r.tags, lane);
        }
    }

    template <class View>
    __device__ __forceinline__ void reuse_neighbors(RayState &r, const View &view) const {
        const int cell = view.cell(0), previous = r.tags[0];
        if (previous < 0 || previous == cell)
            return;
        const int di = cell / nc - previous / nc, dj = cell % nc - previous % nc;
        if (di == 0 && dj == 1) {
            reuse_neighbor<0, 1>(r, view);
            reuse_neighbor<2, 3>(r, view);
        } else if (di == 0 && dj == -1) {
            reuse_neighbor<1, 0>(r, view);
            reuse_neighbor<3, 2>(r, view);
        } else if (di == 1 && dj == 0) {
            reuse_neighbor<0, 2>(r, view);
            reuse_neighbor<1, 3>(r, view);
        } else if (di == -1 && dj == 0) {
            reuse_neighbor<2, 0>(r, view);
            reuse_neighbor<3, 1>(r, view);
        } else if (di == 1 && dj == 1) {
            reuse_neighbor<0, 3>(r, view);
        } else if (di == 1 && dj == -1) {
            reuse_neighbor<1, 2>(r, view);
        } else if (di == -1 && dj == 1) {
            reuse_neighbor<2, 1>(r, view);
        } else if (di == -1 && dj == -1) {
            reuse_neighbor<3, 0>(r, view);
        }
    }

    template <class View>
    __device__ __forceinline__ void add_corner(RayState &r, const View &view, int corner, int w,
                                               const float *rm, float density, float aero,
                                               float strato) const {
        const float sw = view.weight(corner);
        const float tr = (rm[0] + rm[1]) + rm[2];
        float diagonal[3];
#pragma unroll
        for (int k = 0; k < (phase == 1 ? 3 : 4); ++k) {
            const float projector = TransportPolicy::warm ? r.pu_r[k] : frame->pu[k];
            float tensor =
                density * (mix * view.rotate(k, rm) + ((1.f - mix) / 3.f * tr) * projector);
            tensor += (aero * projector) / 2.f;
            if constexpr (TransportPolicy::warm && TransportPolicy::strato &&
                          !TransportPolicy::compact_warm)
                tensor += (strato * projector) / 2.f;
            if constexpr (TransportPolicy::warm)
                r.lane_val[k] += sw * tensor;
            else
                samples[warp].val[w][k] += sw * tensor;
            if (k < 3)
                diagonal[k] = tensor;
        }
        if constexpr (TransportPolicy::warm) {
            const float trace = (diagonal[0] + diagonal[1]) + diagonal[2];
            const bool good = trace >= TRACE_MIN;
            r.lane_log += good ? sw * logf(trace) : 0.f;
            r.lane_wg += good ? sw : 0.f;
            r.lane_am += good ? sw * trace : 0.f;
        }
    }

    template <class View>
    __device__ __forceinline__ void shade_warm_corners(RayState &r, const SampleLane &owner,
                                                       const View &view) const {
        const auto active = [&](int ir) {
            return !TransportPolicy::thin_layers || live_a.contains(ir) ||
                   (ProfilePolicy::strato && live_s.contains(ir));
        };
        if (active(view.ir()) || active(view.ir() + 1)) {
            if (lane == 0) {
                const float cp = view.sample.cp;
                warm_cm[0] = 1.f;
                warm_cm[1] = cp;
                for (int m = 2; m <= SH_L; ++m)
                    warm_cm[m] = (2.f * cp) * warm_cm[m - 1] - warm_cm[m - 2];
            }
            __syncwarp();
        }
#pragma unroll
        for (int corner = 0; corner < 4; ++corner) {
            const int cell = view.cell(corner), ir = view.ir() + corner / 2;
            const bool live = active(ir);
            float aero = 0.f;
            if (live) {
                if (r.tags[corner] != cell)
                    contract_corner_paired(r.cache, warm_c32, r.tags, r.y, src_sh, lane, corner,
                                           cell);
                aero = reduce_scatter_corner_ptr(
                    r.cache, warm_c32 ? warm_c32 + corner * FW : nullptr, warm_cm, corner, lane);
            }
            if (owner.active) {
                float rm[4];
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    rm[k] = src[((int64_t)cell * TransportPolicy::source_rows + k) * FW +
                                owner.wave];
                const float density = TransportPolicy::layered_air
                                          ? view.sample.prof[0]
                                          : support_value(view.height(), hr[ir], true);
                if (live)
                    aero = support_value(
                        view.height(), TransportPolicy::combined_sh ? aero : aero * ha[ir], false);
                add_corner(r, view, corner, owner.wave, rm, density, aero, 0.f);
            }
            __syncwarp();
        }
    }

    __device__ __forceinline__ float2 corner_aerosol(RayState &r, int corner, int cell,
                                                     int ir) const {
        Record &s = samples[warp];
        const bool low = !TransportPolicy::thin_layers || live_a.contains(ir);
        const bool high = !TransportPolicy::thin_layers || live_s.contains(ir);
        if (r.tags[corner] != cell)
            contract_corner(s, r.cache, r.scache, r.tags, r.y, src_sh, lane, corner, cell, nh * nc,
                            low, high);
        float2 result{};
        if constexpr (TransportPolicy::reduce_scatter) {
            if (low || (TransportPolicy::combined_sh && high))
                result.x = reduce_scatter_corner(r.cache, s.c32, s.cm, corner, lane);
            if constexpr (TransportPolicy::strato && !TransportPolicy::combined_sh) {
                if (high)
                    result.y = reduce_scatter_corner(r.scache, s.st_c32, s.cm, corner, lane);
            }
        } else {
#pragma unroll
            for (int w = 0; w < FW; ++w) {
                const float a = reduce_corner_wave(s.cm, r.cache[corner][w], s.c32[corner][w], lane);
                if (lane == w)
                    result.x = a;
                if constexpr (TransportPolicy::strato) {
                    const float b =
                        reduce_corner_wave(s.cm, r.scache[corner][w], s.st_c32[corner][w], lane);
                    if (lane == w)
                        result.y = b;
                }
            }
        }
        return result;
    }

    template <class View>
    __device__ __forceinline__ void shade_corners(RayState &r, SampleScratch &scratch, int64_t ray,
                                                  uint32_t seg, int step, const SampleLane &owner,
                                                  const View &view) {
        if constexpr (TransportPolicy::warm && !TransportPolicy::no_sh)
            reuse_neighbors(r, view);
        if constexpr (TransportPolicy::compact_warm) {
            shade_warm_corners(r, owner, view);
            return;
        }
        const int w = owner.wave;
        if constexpr (TransportPolicy::preload) {
            if (owner.active) {
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    scratch.air[i] = hr[view.ir() + i];
                    scratch.strato[i] = st_density[view.ir() + i];
                }
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    scratch.aero[c] = aerosol_record(seg, ray, owner.sample, c)[w];
                    const int64_t cell = view.cell(c);
#pragma unroll
                    for (int k = 0; k < 4; ++k)
                        scratch.rm[c][k] = src[(cell * SRC_ROWS_ST + k) * FW + w];
                }
                if (sinv_mode == 2)
                    scratch.column.preload_from(column_record(seg, ray, owner.sample));
            }
        }
#pragma unroll
        for (int corner = 0; corner < 4; ++corner) {
            const int cell = view.cell(corner), ir = view.ir() + corner / 2;
            float2 aerosol{};
            if constexpr (TransportPolicy::warm && !TransportPolicy::no_sh)
                aerosol = corner_aerosol(r, corner, cell, ir);
            if constexpr (TransportPolicy::column_records && TransportPolicy::warm) {
                if constexpr (TransportPolicy::consumer) {
                    if constexpr (TransportPolicy::preload)
                        aerosol.x = owner.active ? scratch.aero[corner] : 0.f;
                    else if (lane < FW)
                        aerosol.x = aerosol_record(seg, ray, step, corner)[lane];
                } else if (TransportPolicy::producer && lane < FW) {
                    aerosol_record(seg, ray, step, corner)[lane] = aerosol.x;
                }
            }
            if (owner.active && !TransportPolicy::no_output) {
                float rm[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    if constexpr (first)
                        rm[k] = gm[((int64_t)cell * 4 + k) * FW + w];
                    else if constexpr (TransportPolicy::preload)
                        rm[k] = scratch.rm[corner][k];
                    else
                        rm[k] = src[((int64_t)cell * TransportPolicy::source_rows + k) * FW + w];
                }
                float density;
                if constexpr (first) {
                    density = samples[warp].prof[0];
                } else {
                    const float air = TransportPolicy::preload ? scratch.air[corner / 2] : hr[ir];
                    density = support_value(view.height(), air, true);
                    if constexpr (!TransportPolicy::combined_sh)
                        aerosol.x *= ha[ir];
                    aerosol.x = support_value(view.height(), aerosol.x, false);
                    if constexpr (TransportPolicy::strato) {
                        aerosol.y *=
                            TransportPolicy::preload ? scratch.strato[corner / 2] : st_density[ir];
                        aerosol.y = support_value(view.height(), aerosol.y, false);
                    }
                }
                add_corner(r, view, corner, w, rm, density, aerosol.x, aerosol.y);
            }
            __syncwarp();
        }
    }

#ifdef AEROSOL_POL
    // ---- Polarized aerosols ----

    // Q and U scattered into the ray from the E and B rows of the four corners. The two layers share the
    // angular weights, so their densities join before the contraction.
    __device__ __forceinline__ void warm_polarization(const Record &s, int w, float &q, float &u) const {
        constexpr int layers = ProfilePolicy::strato ? 2 : 1;
#pragma unroll 1
        for (int corner = 0; corner < 4; ++corner) {
            const int ir = s.ir + corner / 2;
            // Leave out the same thin layers as the combined scalar plane, each by itself.
            const bool low = !TransportPolicy::thin_layers || live_a.contains(ir);
            const bool high = !TransportPolicy::thin_layers || live_s.contains(ir);
            if (!low && !high)
                continue;
            const float *rows = src + ((int64_t)(s.cell[corner] + 1) * TransportPolicy::source_rows -
                                       layers * POL_MODES) * FW + w;
            const float tropo = low ? support_value(s.h, ha[ir], false) : 0.f;
            float strato = 0.f;
            if constexpr (ProfilePolicy::strato)
                strato = high ? support_value(s.h, st_density[ir], false) : 0.f;
            float sum_q = 0.f, sum_u = 0.f;
#pragma unroll 1
            for (int mode = 0; mode < POL_MODES; ++mode) {
                float value = tropo * rows[mode * FW];
                if constexpr (ProfilePolicy::strato)
                    value += strato * rows[(POL_MODES + mode) * FW];
                sum_q += pol->point.q[mode] * value;
                sum_u += pol->point.u[mode] * value;
            }
            q += s.sw[corner] * sum_q;
            u += s.sw[corner] * sum_u;
        }
    }

    // Direct sunlight scatters with the full P12 in the plane of the ray and the solar axis, so it has no
    // U. Ground light enters through the degree 2 to 4 moments of its radiance at the corners.
    __device__ __forceinline__ void first_polarization(const Record &s, int w, float &q, float &u) const {
        float ground_q[3] = {}, ground_u[3] = {};
#pragma unroll 1
        for (int corner = 0; corner < 4; ++corner) {
            const float *light = pol_ground + (int64_t)s.cell[corner] * POL_E * FW + w;
#pragma unroll
            for (int mode = 0; mode < POL_E; ++mode) {
                const float value = s.sw[corner] * light[mode * FW];
                const int degree = mode < 3 ? 0 : mode < 7 ? 1 : 2;
                ground_q[degree] += pol->point.q[mode] * value;
                ground_u[degree] += pol->point.u[mode] * value;
            }
        }
        float od = 0.f;
        for (int k = 0; k < NCOMP; ++k)
            od += s.sc[k] * ext[k * FW + w];
#ifdef STRATO
        od += s.st_sc * st_ext[w];
#endif
        const float sun = s.lit ? expf(-od) : 0.f;
        const auto layer = [&](int index, float load) {
            const float *beta = pol_beta + index * 3 * FW + w;
            const float *row = pol_p12 + (index * pol_nodes + pol->ray.knot) * FW + w;
            const float p12 = row[0] + pol->ray.fraction * (row[FW] - row[0]);
            q += load * (sun * p12 +
                         ((beta[0] * ground_q[0] + beta[FW] * ground_q[1]) + beta[2 * FW] * ground_q[2]));
            u += load * ((beta[0] * ground_u[0] + beta[FW] * ground_u[1]) + beta[2 * FW] * ground_u[2]);
        };
        layer(0, s.prof[1] * asca[w]);
#ifdef STRATO
        layer(1, s.st_prof * st_sca[w]);
#endif
    }

    // The added tensor has no trace, so it leaves the log-trace moments of the corner blend alone.
    __device__ __forceinline__ void shade_polarization(RayState &r, const SampleLane &owner) {
        if constexpr (phase != 1) {  // the flux needs only the trace
            Record &s = samples[warp];
            const PolRay &ray = pol->ray;
            if (lane < POL_MODES)
                pol->point.set(lane, ray.W, ray.X, ray.ex * s.cx + ray.ey * s.sx, ray.ey * s.cx - ray.ex * s.sx);
            __syncwarp();
            if (owner.active) {
                float q = 0.f, u = 0.f;
                if constexpr (first) {
                    first_polarization(s, owner.wave, q, u);
                    ray.add(s.val[owner.wave], q, u);
                } else {
                    warm_polarization(s, owner.wave, q, u);
                    ray.add(r.lane_val, q, u);
                }
            }
            __syncwarp();
        }
    }
#endif // AEROSOL_POL

    // ---- Source and attenuation ----

    __device__ __forceinline__ void initialize_wave(RayState &r, int w) {
        if constexpr (TransportPolicy::warm) {
            r.lane_log = r.lane_wg = r.lane_am = 0;
            for (int k = 0; k < 4; k++)
                r.lane_val[k] = 0;
        } else {
            Record &s = samples[warp];
            float od = 0;
            for (int k = 0; k < NCOMP; k++)
                od += s.sc[k] * ext[k * FW + w];
            if constexpr (TransportPolicy::strato)
                od += point_strato_sc(s) * st_ext[w];
            const float sun = s.lit ? expf(-od) : 0.f, ga = s.c32[0][w];
            float phase_value = r.sunphase;
            if constexpr (TransportPolicy::tropo_mie)
                phase_value = tropo_phase(r.d[2], w, asca + FW);
            const float beam = (s.prof[1] * asca[w]) * (sun * phase_value + ga);
            const float ray = (sun * s.prof[0]) * ext[w];
            float strato_beam = 0.f;
            if constexpr (TransportPolicy::strato)
                strato_beam =
                    (point_strato_prof(s) * st_sca[w]) * (sun * r.strato_sunphase + s.st_c32[0][w]);
            first_source(s.val[w], frame->pu, frame->direct, mix, ray, beam, strato_beam);
        }
    }

    __device__ __forceinline__ void initialize_source(RayState &r, const SampleLane &ownership) {
        if constexpr (TransportPolicy::warm || TransportPolicy::strato) {
            if (ownership.active)
                initialize_wave(r, ownership.wave);
        } else if (lane == 0) {
            for (int w = 0; w < FW; ++w)
                initialize_wave(r, w);
        }
    }

    __device__ __forceinline__ float column_depth(const RayState &r, const SampleScratch &scratch,
                                                  int64_t ray, uint32_t seg, int step, int w,
                                                  float depth) {
        if (sinv_mode == 1) {
            column_record(seg, ray, step).write_basis(w, depth);
            if constexpr (TransportPolicy::record) {
                if (w == 0 && vp_records) {
                    const Record &s = samples[warp];
                    vp_records[(int64_t)(seg - ray) * nq + step] =
                        make_int2(s.cell[0], __float_as_int(s.cm[1]));
                }
            }
        }
        if (sinv_mode != 2)
            return depth;
        constexpr bool cached = TransportPolicy::preload;
        const ColumnRecord &record = cached ? scratch.column : column_record(seg, ray, step);
        float total = 0.f;
        for (int k = 0; k < NCOMP; ++k)
            total += record.component(k) * (cached ? r.ray_ext[k] : ext[k * FW + w]);
        total += record.stratosphere() * (cached ? r.ray_st_ext : st_ext[w]);
        return total;
    }

    template <class View>
    __device__ __forceinline__ void attenuate_sample(RayState &r, SampleScratch &scratch,
                                                     int64_t ray, uint32_t seg, int step, int step0,
                                                     const PathSegment &path,
                                                     const NodeWeights &node,
                                                     const SampleLane &ownership,
                                                     const View &view) {
        const float sample_ds = view.sample.ds;
        if constexpr (TransportPolicy::compact_warm) {
            const int bi = step - step0;
            float mp[NCOMP];
#pragma unroll
            for (int k = 0; k < NCOMP; ++k)
                mp[k] = __shfl_sync(0xffffffffu, r.lane_mp[k], bi);
            const float mp_st = __shfl_sync(0xffffffffu, r.lane_mp_st, bi);
            const float dt6 = __shfl_sync(0xffffffffu, r.lane_dt, bi);
            if (ownership.active) {
                const int w = ownership.wave;
                const bool ok = r.lane_wg > 0.f && r.lane_am >= TRACE_MIN;
                const float lane_scale =
                    ok ? expf(r.lane_log - r.lane_wg * logf(r.lane_am / r.lane_wg)) : 1.f;
                const float bk =
                    extinction_at(view.sample.prof, point_strato_prof(view.sample), optics, w);
                const float bm = extinction_at(mp, mp_st, optics, w);
                r.sp_acc += dt6 * ((r.sp_b + bk) + 4.f * bm);
                r.sp_b = bk;
                const float mid = (r.tau_lane - r.tc_lane) + r.sp_acc;
                const float lane_att = sample_ds * expf(-mid);
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    if (k == 3 && phase == 1)
                        continue;
                    kah(r.lane_rad[k], r.lane_rc[k], (r.lane_val[k] * lane_scale) * lane_att);
                }
            }
            return;
        }

        if (ownership.active && !TransportPolicy::producer) {
            const int w = ownership.wave;
            Record &s = samples[warp];
            if (sinv_mode != 2) {
                const float tk = path.node(node.u);
                const float bk = extinction_at(s.prof, point_strato_prof(s), optics, w);
                r.sp_acc += simpson_piece(path, r.sp_t, tk, r.sp_b, bk, optics, w);
                r.sp_t = tk;
                r.sp_b = bk;
            }
            float depth = (r.tau_lane - r.tc_lane) + r.sp_acc;
            if constexpr (TransportPolicy::warm) {
                if constexpr (TransportPolicy::column_records)
                    depth = column_depth(r, scratch, ray, seg, step, w, depth);
                if constexpr (!TransportPolicy::record) {
                    const bool ok = r.lane_wg > 0.f && r.lane_am >= TRACE_MIN;
                    const float scale =
                        ok ? expf(r.lane_log - r.lane_wg * logf(r.lane_am / r.lane_wg)) : 1.f;
                    const float att = sample_ds * expf(-depth);
#pragma unroll
                    for (int k = 0; k < (phase == 1 ? 3 : 4); ++k) {
                        const float value = (r.lane_val[k] * scale) * att;
                        if constexpr (TransportPolicy::slim_rays)
                            scratch.paired[k] = value;
                        else
                            kah(r.lane_rad[k], r.lane_rc[k], value);
                    }
                }
            } else {
                s.att[w] = sample_ds * expf(-depth);
            }
        }
        if constexpr (TransportPolicy::slim_rays)
            accumulate_pair<phase == 1 ? 3 : 4>(lane, ownership, scratch.paired, r.lane_rad,
                                                r.lane_rc);
    }

    // ---- Cell storage, ray ordering, and projection ----

    __device__ __forceinline__ bool select_cell(int &cell, int &part) const {
        if constexpr (TransportPolicy::split_cells) {
            if (cell >= cells * SPLIT_S)
                return false;
            const int unit = cell_order[cell];
            cell = unit / SPLIT_S;
            part = unit % SPLIT_S;
        } else {
            if constexpr (!TransportPolicy::slim_rays)
                if (cell >= cells)
                    return false;
            if constexpr (TransportPolicy::queue_cells)
                cell = cell_order[cell];
        }
        return true;
    }

    __device__ __forceinline__ void initialize_layers() {
        if constexpr (TransportPolicy::thin_layers) {
            live_a = LayerMask::from_grid(nh, lane, hr, ha);
            if constexpr (ProfilePolicy::strato)
                live_s = LayerMask::from_grid(nh, lane, hr, st_density);
        }
    }

    __device__ __forceinline__ SharedViews bind_shared(int cell, int part, float *shared) {
        SharedStorage storage{reinterpret_cast<unsigned char *>(shared), warp, nwarps};
        SharedViews memory{};
        memory.nm = phase == 0 ? NMOM * FW : 0;
        if constexpr (TransportPolicy::global_accum) {
            const int64_t base = (int64_t)cell * memory.nm;
            memory.acc = moments + base;
            memory.error = moment_error + base;
            if constexpr (TransportPolicy::split_cells) {
                if (part > 0) {
                    const int64_t stride = (int64_t)cells * memory.nm;
                    memory.acc = split_scratch + 2 * (part - 1) * stride + base;
                    memory.error = memory.acc + stride;
                }
            }
        } else {
            memory.acc = storage.array<float>(memory.nm);
            memory.error = storage.array<float>(memory.nm);
        }
        memory.ground = storage.array<ProjectionSum>(FW);
        memory.Y = storage.array<float>(nwarps * YPAD);
        memory.rads = storage.array<float>(nwarps * 4 * FW);
        if constexpr (!TransportPolicy::compact_warm)
            memory.err = storage.array<float>(nwarps * 4 * FW);
        memory.cosdest = storage.array<float>(nwarps * 33);

        if constexpr (TransportPolicy::compact_warm) {
            cell_B = storage.array<float>(12);
            warm_cm = storage.per_warp<float>(33);
            if constexpr (SH_L == 32)
                warm_c32 = storage.per_warp<float>(4 * FW);
            frame = storage.per_warp<RayFrame>(1);
        } else {
            samples = storage.array<Record>(nwarps);
            frame = storage.per_warp<RayFrame>(1);
            constexpr bool fused_scratch =
                TransportPolicy::ground_fused && !TransportPolicy::split_rays && phase != 2;
            ground_phase = storage.per_warp<float>(fused_scratch ? 162 : 32);
        }
#ifdef AEROSOL_POL
        pol = storage.per_warp<PolScratch>(1);
#endif
        if constexpr (TransportPolicy::batched_points)
            pts = storage.per_warp<PtBatch>(TransportPolicy::batch_size);
        if constexpr (TransportPolicy::sort_rays)
            order = storage.array<RayOrder>(1);
        return memory;
    }

    __device__ __forceinline__ void initialize_outputs(int cell, const SharedViews &memory) {
        if constexpr (TransportPolicy::split_rays) {
            if constexpr (!TransportPolicy::slim_rays) {
                if (cell_off[cell] == cell_off[cell + 1]) {
                    float zero = 0.f;
                    for (int k = tid; k < memory.nm; k += blockDim.x)
                        memory.acc[k] = zero;
                    for (int w = tid; w < FW; w += blockDim.x)
                        flux[cell * FW + w] = zero * (albedo / PI);
                }
            }
        } else {
            for (int k = tid; k < memory.nm; k += blockDim.x) {
                memory.acc[k] = 0.f;
                memory.error[k] = 0.f;
            }
            for (int w = tid; w < FW; w += blockDim.x)
                memory.ground[w] = {};
            SECTION_SYNC(__syncthreads());
        }
    }

    __device__ __forceinline__ void schedule_window(int64_t window, int count) {
        for (int t = tid; t < count; t += blockDim.x) {
            const int64_t ray = window + t;
            order->key[t] =
                (unsigned char)min((int64_t)255, (int64_t)(edge_off[ray + 1] - edge_off[ray]));
        }
        __syncthreads();
        for (int t = tid; t < count; t += blockDim.x) {
            const int key = order->key[t];
            int rank = 0;
            for (int j = 0; j < count; ++j)
                rank += (order->key[j] > key) || (order->key[j] == key && j < t);
            order->permutation[rank] = (unsigned char)t;
        }
        __syncthreads();
    }

    __device__ __forceinline__ int64_t ordered_ray(int64_t slot, int64_t window) const {
        if constexpr (TransportPolicy::sort_rays)
            return window + (int64_t)order->permutation[slot - window];
        return slot;
    }

    __device__ __forceinline__ void project_completed_cell(int cell, int64_t ray_lo, int64_t cb,
                                                           int64_t ce, const SharedViews &memory,
                                                           const float *target, float *y,
                                                           float *cd) {
        __threadfence();
        float *mrow = moments + (int64_t)cell * memory.nm;
        float *error = moment_error + (int64_t)cell * memory.nm;
        ProjectionSum gsum{};
#pragma unroll 1
        for (int64_t r = cb; r < ce; r++) {
            const float *drow = dirs + 3 * r;
            const float st = hypotf(drow[0], drow[1]);
            sh_basis(drow[2], st, lane, y, aa, bb, dd);
            if (lane == 0)
                projection_cosines(cd, drow[0], st);
            __syncwarp();
#ifdef AEROSOL_POL
            pol->projection.prepare(pol->ray, drow, target, lane);
#endif
            const float *rr = ray_rads + (r - ray_lo) * 4 * FW;
            const float weight = weights[r];
#pragma unroll 1
            for (int k = lane; k < memory.nm; k += 32) {
                const ProjectionRay<true> ray{rr + 4 * (k % FW)};
                ProjectionSum a = r == cb ? ProjectionSum{} : ProjectionSum{mrow[k], error[k]};
#ifdef AEROSOL_POL
                if (k / FW >= 4 + K) {
                    const float light[4] = {ray.read(0), ray.read(1), ray.read(2), ray.read(3)};
                    a.add(weight * pol->projection.moment(k / FW - (4 + K), light));
                } else
#endif
                a.add(ray.moment(k / FW, weight, y, cd));
                error[k] = a.error;
                mrow[k] = r + 1 == ce ? a.value() : a.sum;
            }
            if (lane < FW) {
                const ProjectionRay<true> ray{rr + 4 * lane};
                gsum.add(ray.trace() * ground_weight(target, drow, weight));
            }
            __syncwarp();
        }
        if (lane < FW)
            flux[cell * FW + lane] = gsum.value() * (albedo / PI);
    }

    __device__ __forceinline__ void publish_ray(int cell, int64_t ray, int64_t ray_lo,
                                                const SharedViews &memory, const float *target,
                                                float *y, float *rad, float *cd) {
        __syncwarp();
        for (int k = lane; k < 4 * FW; k += 32)
            ray_rads[(ray - ray_lo) * 4 * FW + k] = rad[k];
        if constexpr (!TransportPolicy::ray_limit) {
            __threadfence();
            __syncwarp();
            const int64_t cb = cell_off[cell], ce = cell_off[cell + 1];
            int done = 0;
            if (lane == 0)
                done = atomicAdd(ray_sync + 1 + cell, 1);
            done = __shfl_sync(0xffffffff, done, 0);
            if (done == (int)(ce - cb) - 1)
                project_completed_cell(cell, ray_lo, cb, ce, memory, target, y, cd);
        }
    }

    // ---- Block & cell execution loops ----

    __device__ __forceinline__ void trace_queued_rays(const SharedViews &memory) {
        const int64_t ray_lo = cell_off[0], ray_hi = cell_off[cells];
        int limit = 0;
        if constexpr (TransportPolicy::ray_limit)
            limit = ray_sync[1 + cells];
        for (;;) {
            int q = 0;
            if (lane == 0)
                q = atomicAdd(ray_sync, 1);
            q = __shfl_sync(0xffffffff, q, 0);
            if ((TransportPolicy::ray_limit && q >= limit) || ray_lo + q >= ray_hi)
                break;
            const int64_t ray = ray_lo + q;
            const int cell = cell_for_ray(cell_off, cells, ray);
            const float *p = starts + 5 * (int64_t)cell, *target = targets + 9 * cell;
            float B[9];
            for (int k = 0; k < 9; ++k)
                B[k] = target[k];
            float *y = memory.Y + warp * YPAD, *rad = memory.rads + warp * 4 * FW;
            float *rc = memory.err + warp * 4 * FW, *cd = memory.cosdest + warp * 33;
            trace_ray(cell, ray, p, target, B, y, rad, rc, cd);
            publish_ray(cell, ray, ray_lo, memory, target, y, rad, cd);
        }
    }

    __device__ __forceinline__ void accumulate_round(int64_t round, int64_t end, int64_t window,
                                                     const SharedViews &memory,
                                                     const float *target) {
        SECTION_BEGIN()
        const int count = min((int64_t)nwarps, end - round);
        for (int k = tid; k < memory.nm; k += blockDim.x) {
            const int moment = k / FW, w = k % FW;
            ProjectionSum acc{memory.acc[k], memory.error[k]};
            for (int wp = 0; wp < count; ++wp) {
                const ProjectionRay<false> ray{memory.rads + 4 * (wp * FW + w)};
                const float weight = weights[ordered_ray(round + wp, window)];
#ifdef AEROSOL_POL
                if (moment >= 4 + K)
                    acc.add(weight * pol[wp - warp].projection.moment(moment - (4 + K), ray.components));
                else
#endif
                acc.add(ray.moment(moment, weight, memory.Y + wp * YPAD, memory.cosdest + wp * 33));
            }
            memory.acc[k] = acc.sum;
            memory.error[k] = acc.error;
        }
        for (int w = tid; w < FW; w += blockDim.x) {
            for (int wp = 0; wp < count; ++wp) {
                const int64_t index = ordered_ray(round + wp, window);
                const ProjectionRay<false> ray{memory.rads + 4 * (wp * FW + w)};
                memory.ground[w].add(ray.trace() *
                                     ground_weight(target, dirs + 3 * index, weights[index]));
            }
        }
        SECTION_END(5)
    }

    __device__ __forceinline__ void trace_cell_rays(int cell, int part, const SharedViews &memory) {
        const float *p = starts + 5 * (int64_t)cell, *target = targets + 9 * cell;
        const float *B_ptr;
        [[maybe_unused]] float B_local[9];
        if constexpr (TransportPolicy::compact_warm) {
            if (tid < 9)
                cell_B[tid] = target[tid];
            __syncthreads();
            B_ptr = cell_B;
        } else {
            for (int k = 0; k < 9; ++k)
                B_local[k] = target[k];
            B_ptr = B_local;
        }
        int64_t begin = cell_off[cell], end = cell_off[cell + 1];
        if constexpr (TransportPolicy::split_cells) {
            const int64_t count = end - begin;
            const int64_t b = begin + count * part / SPLIT_S;
            const int64_t e = begin + count * (part + 1) / SPLIT_S;
            begin = b;
            end = e;
        }
        for (int64_t round = begin; round < end; round += nwarps) {
            int64_t window = 0;
            if constexpr (TransportPolicy::sort_rays) {
                const int width = 32 * nwarps;
                window = begin + ((round - begin) / width) * width;
                const int count = (int)min((int64_t)width, end - window);
                if (round == window)
                    schedule_window(window, count);
            }
            int64_t ray = round + warp;
            if constexpr (TransportPolicy::sort_rays)
                ray = ray < end ? ordered_ray(ray, window) : end;
            float *y = memory.Y + warp * YPAD, *rad = memory.rads + warp * 4 * FW;
            float *rc = memory.err ? memory.err + warp * 4 * FW : nullptr;
            float *cd = memory.cosdest + warp * 33;
            if (ray < end)
                trace_ray(cell, ray, p, target, B_ptr, y, rad, rc, cd);
            if (phase == 2)
                SECTION_SYNC(__syncwarp());
            else
                SECTION_SYNC(__syncthreads());
            if (phase != 2 && !TransportPolicy::no_output)
                accumulate_round(round, end, window, memory, target);
            if (phase != 2)
                SECTION_SYNC(__syncthreads());
        }
    }

    __device__ __forceinline__ void finish_split_cell(int cell, int part,
                                                      const SharedViews &memory) {
        for (int w = tid; w < FW; w += blockDim.x)
            split_flux[((int64_t)part * cells + cell) * FW + w] = memory.ground[w];
        __threadfence();
        __syncthreads();
        const bool last = tid == 0 && atomicAdd(split_count + cell, 1) == SPLIT_S - 1;
        if (!__syncthreads_or(last))
            return;
        __threadfence();
        for (int w = tid; w < FW; w += blockDim.x) {
            ProjectionSum ground{};
            for (int q = 0; q < SPLIT_S; ++q) {
                const auto *v = split_flux + ((int64_t)q * cells + cell) * FW + w;
                ground.add(__ldcg(&v->sum));
                ground.add(__ldcg(&v->error));
            }
            flux[cell * FW + w] = ground.value() * (albedo / PI);
        }
        if constexpr (phase == 0) {
            const int64_t stride = (int64_t)cells * memory.nm;
            for (int k = tid; k < memory.nm; k += blockDim.x) {
                const int64_t idx = (int64_t)cell * memory.nm + k;
                ProjectionSum value{__ldcg(moments + idx), __ldcg(moment_error + idx)};
                for (int q = 1; q < SPLIT_S; ++q) {
                    const float *row = split_scratch + 2 * (q - 1) * stride + idx;
                    value.add(__ldcg(row));
                    value.add(__ldcg(row + stride));
                }
                moments[idx] = value.value();
            }
        }
    }

    __device__ __forceinline__ void finish_cell(int cell, int split_part,
                                                const SharedViews &memory) {
        if constexpr (TransportPolicy::split_rays || TransportPolicy::no_output || phase == 2) {
            return;
        } else if constexpr (TransportPolicy::split_cells) {
            finish_split_cell(cell, split_part, memory);
        } else {
            if constexpr (phase == 0)
                for (int k = tid; k < memory.nm; k += blockDim.x)
                    moments[(int64_t)cell * memory.nm + k] = memory.acc[k] + memory.error[k];
            for (int w = tid; w < FW; w += blockDim.x)
                flux[cell * FW + w] = memory.ground[w].value() * (albedo / PI);
        }
    }
};

// Full-bundle tests include both definitions of sos_fused. Select just one.
#ifndef FAST_FIRST
// Bind the arguments from solve/transport_arguments.py to Transport::run.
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
#ifdef SINV
    float *slim_aero, int2 *vp_records, float *slim_dump,
#endif
    const float *src_sh,
#ifdef STRATO
    const float *st_ext, const float *st_sca, const float *st_chi, const float *st_density,
    const float *st_sun_col, const float *st_end_col, float st_center, float st_sigma, float st_norm,
#endif
    const float *profile_table, int profile_mask, float air_surface, float *moment_error,
    const RayGeometry *ray_geometry
#ifdef AEROSOL_POL
    , int pol_nodes, const float *pol_beta, const float *pol_angles, const float *pol_p12,
    const float *pol_ground
#endif
#ifdef LPT_ACTIVE
    , const int *cell_order
#endif
#ifdef SPLIT_ACTIVE
    , float *split_scratch, ProjectionSum *split_flux, int *split_count
#endif
    SECTION_PARAM
#ifdef FL_SPLIT_ON
    , float *ray_rads, int *ray_sync
#endif
) {
    Transport<Sample> transport;
    transport.cells = cells;
    transport.nh = nh;
    transport.nc = nc;
    transport.nq = nq;
    transport.nsh = nsh;
    transport.nsx = nsx;
    transport.first_arg = first_arg;
    transport.phase_arg = phase_arg;
    transport.boundary_arg = boundary_arg;
    transport.cell_off = cell_off;
    transport.starts = starts;
    transport.targets = targets;
    transport.dirs = dirs;
    transport.weights = weights;
    transport.edge_off = edge_off;
    transport.edges = edges;
    transport.ray_geometry = ray_geometry;
    transport.lower = lower;
    transport.end_j = end_j;
    transport.end_f = end_f;
    transport.end_col = end_col;
    transport.hits = hits;
    transport.gu = gu;
    transport.gw = gw;
    transport.aa = aa;
    transport.bb = bb;
    transport.dd = dd;
    transport.h = h;
    transport.chi = chi;
    transport.hr = hr;
    transport.ha = ha;
    transport.ext = ext;
    transport.asca = asca;
    transport.sun_h = sun_h;
    transport.sun_col = sun_col;
    transport.gm = gm;
    transport.goff = goff;
    transport.gdir = gdir;
    transport.gval = gval;
    transport.height = height;
    transport.aerosol_g = aerosol_g;
    transport.mix = mix;
    transport.albedo = albedo;
    transport.src = src;
    transport.boundary = boundary;
    transport.moments = moments;
    transport.moment_error = moment_error;
    transport.flux = flux;
    transport.query = query;
#ifdef SINV
    transport.slim_aero = slim_aero;
    transport.vp_records = vp_records;
    transport.slim_dump = slim_dump;
#endif
    transport.src_sh = src_sh;
#ifdef STRATO
    transport.st_ext = st_ext;
    transport.st_sca = st_sca;
    transport.st_chi = st_chi;
    transport.st_density = st_density;
    transport.st_sun_col = st_sun_col;
    transport.st_end_col = st_end_col;
    transport.st_center = st_center;
    transport.st_sigma = st_sigma;
    transport.st_norm = st_norm;
#endif
    transport.profile_table = profile_table;
    transport.profile_mask = profile_mask;
    transport.air_surface = air_surface;
#ifdef AEROSOL_POL
    transport.pol_nodes = pol_nodes;
    transport.pol_beta = pol_beta;
    transport.pol_angles = pol_angles;
    transport.pol_p12 = pol_p12;
    transport.pol_ground = pol_ground;
#endif
#ifdef LPT_ACTIVE
    transport.cell_order = cell_order;
#ifdef SPLIT_ACTIVE
    transport.split_scratch = split_scratch;
    transport.split_flux = split_flux;
    transport.split_count = split_count;
#endif
#endif
#ifdef EXP_SECTION_CLOCKS
    transport.section_clocks = section_clocks;
#endif
#ifdef FL_SPLIT_ON
    transport.ray_rads = ray_rads;
    transport.ray_sync = ray_sync;
#endif
    transport.run();
}
#endif // !FAST_FIRST
