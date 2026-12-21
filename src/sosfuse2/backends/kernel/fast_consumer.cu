// ---- Fast warm ray consumer ----
// Read fast_transport.cu for the point records and angular tables that feed this kernel.
// A block stages a grid. Each warp then walks a ray, sharing node geometry across
// wavelengths. Compare sample and SimpsonPrefix in numpy_reference.py.

#ifndef LUT_ONLY
#ifdef FAST_VPROD_ON

// Extinction is always shared. Use the original grid pointers for axes that
// exceed the cache. The two axes can fall back independently.
struct SlimBlock {
    static constexpr int capacity = 128;
    float ext[NCOMP + ProfilePolicy::strato][FAST_WAVE_STRIDE];
    float h[capacity], chi[capacity];
#ifndef LAYERED_AIR
    float hr[capacity];
#endif
#ifndef STRATO
    float ha[capacity];
#endif
#ifndef SH_ANGLE_BINS
    LayerMask live;
#endif

    __device__ __forceinline__ SlimGrid stage(SlimGrid grid, const float *coeff,
                                               const float *st_ext, const float *st_density,
                                               int tid) {
        for (int i = tid; i < NCOMP * FW; i += FAST_THREADS)
            ext[i / FW][i % FW] = coeff[i];
#ifdef STRATO
        if (tid < FW)
            ext[NCOMP][tid] = st_ext[tid];
#endif
#ifndef SH_ANGLE_BINS
        if (tid < 32) {
            const auto mask = LayerMask::from_grid(grid.nh, tid, grid.hr, grid.ha, st_density);
            if (tid == 0)
                live = mask;
        }
#endif
        if (grid.nh <= capacity) {
            for (int i = tid; i < grid.nh; i += FAST_THREADS) {
                h[i] = grid.h[i];
#ifndef LAYERED_AIR
                hr[i] = grid.hr[i];
#endif
#ifndef STRATO
                ha[i] = grid.ha[i];
#endif
            }
            grid.h = h;
#ifndef LAYERED_AIR
            grid.hr = hr;
#endif
#ifndef STRATO
            grid.ha = ha;
#endif
        }
        if (grid.nc <= capacity) {
            for (int i = tid; i < grid.nc; i += FAST_THREADS)
                chi[i] = grid.chi[i];
            grid.chi = chi;
        }
        __syncthreads();
        return grid;
    }

    __device__ __forceinline__ float extinction(const float *values, float strato, int w) const {
        float result = 0.f;
#pragma unroll
        for (int k = 0; k < NCOMP; ++k)
            result = fmaf(values[k], ext[k][w], result);
        if constexpr (ProfilePolicy::strato)
            result = fmaf(strato, ext[NCOMP][w], result);
        return result;
    }

    template <class Point>
    __device__ __forceinline__ float extinction(const Point &point, int w) const {
        if constexpr (ProfilePolicy::strato)
            return extinction(point.prof, point.st_prof, w);
        return extinction(point.prof, 0.f, w);
    }
};

struct SlimWarp {
    alignas(16) SlimFrame frame;  // shade_slim reads frame.pu as float4
    PanelSample panels[FAST_BATCH + 1];
    SlimPoint points[FAST_BATCH];
#ifdef SH_ANGLE_BINS
    int theta_knot;
    float4 theta_weights;
    ShFootprint footprint[FAST_BATCH];
#endif

    __device__ __forceinline__ void prepare(const float *target, const float *d, int lane) {
        if (lane == 0) {
            frame.project(target, d);
#ifdef SH_ANGLE_BINS
            const ShSpline theta(atan2f(frame.st, d[2]) * (SH_ANGLE_BINS / PI));
            theta_knot = theta.knot;
            theta_weights = make_float4(theta.w[0], theta.w[1], theta.w[2], theta.w[3]);
#endif
        }
        __syncwarp();
    }

    // Direct launch records have a fixed slot per stored node. Layered air
    // has no aerosols, and its shell pieces have no stored point numbers.
    __device__ __forceinline__ void aerosol(const float *records, int64_t base,
                                             int i, int w, float *values) const {
#ifdef SH_ANGLE_BINS
        sh_corners(footprint[i], theta_weights, w, values);
#elif !defined(LAYERED_AIR)
        const int flags = points[i].live_rows;
#pragma unroll
        for (int c = 0; c < 4; ++c)
            if (flags & (1 << (c / 2)))
                values[c] = records[((base + i) * 4 + c) * AERO_W + w];
#endif
    }
};

// Each lane holds one wavelength's prefix and sum. The lower half also owns
// the compensated ray sum. Input pointers are shared by the whole warp.
struct SlimRay {
    const SlimBlock &block;
    SlimWarp &warp;
    SlimGrid grid;
    const float *p, *d, *src, *records;
    float mix;
    int lane, nq;
    const float *gu, *gw;
    float rad[4] = {}, correction[4] = {};
    float tau = 0.f, tau_correction = 0.f;

    template <class Profile>
    __device__ __forceinline__ float stage_batch(const PathSegment &path, const Profile &profile,
                                                 int step0, int count, bool last, float previous) const {
        // No lane may overwrite a point still in use by the preceding batch.
        __syncwarp();
        SlimNode sample{};
        if (lane < count) {
            SlimPoint &point = warp.points[lane];
            // These lanes own consecutive nodes. Load both weights here to
            // avoid keeping two more registers live throughout the ray.
            const int step = step0 + lane;
            sample = point_slim(point, p, d, warp.frame, path, gu[step], gw[step],
                                grid.h, grid.nh, grid.chi, grid.nc);
            mix_slim(point, warp.frame, mix);
            grid.densities(point, sample.height, profile);
#ifdef SH_ANGLE_BINS
            sh_footprint(warp.footprint[lane], point, sample.height,
                         reinterpret_cast<const float *const *>(records), warp.theta_knot, sample.phi);
#else
            const int ir = point.ir;
            const bool supported = !outside_support(sample.height, false);
            const int low = supported && block.live.contains(ir);
            const int high = supported && block.live.contains(ir + 1);
            point.live_rows = low | (high << 1);
#endif
        }
        const auto bounds = panel_bounds(path, lane, count, last, sample.t, previous);
        float mid_h = 0.f;
        if (bounds.active) {
            mid_h = path.height(bounds.midpoint());
            warp.panels[lane].width6 = path.width(bounds.left, bounds.right) * (1.f / 6.f);
        }
        // The upper half evaluates midpoints while the lower half evaluates nodes.
        constexpr int shift = SampleLane::half_width;
        const float midpoint = __shfl_up_sync(0xffffffffu, mid_h, shift);
        const int mid = lane - shift;
        const bool is_node = lane < count;
        if (is_node || (mid >= 0 && mid < count + int(last))) {
            float values[NCOMP], strato = 0.f;
            profile_at(is_node ? sample.height : midpoint, profile, values, strato);
            if (is_node) {
#pragma unroll
                for (int k = 0; k < NCOMP; ++k)
                    warp.points[lane].prof[k] = values[k];
                warp.points[lane].st_prof = strato;
            } else {
                warp.panels[mid].store(values, strato);
            }
        }
        const float next = __shfl_sync(0xffffffffu, sample.t, count - 1);
        __syncwarp();
        return next;
    }

    __device__ __forceinline__ void consume_batch(PairedPrefix &prefix, float prior,
                                                   int64_t base, int count) {
        // Sum alternate nodes locally, then merge the two halves once per batch.
        float batch[4] = {};
        for (int i = 0; i < count; i += 2) {
            const auto owner = SampleLane::paired(lane, i, count);
            const SlimPoint &point = warp.points[owner.sample];
            const PanelSample &mid = warp.panels[owner.sample];
            SlimSource light;
            float beta = 0.f, midpoint = 0.f;
            if (owner.active) {
                const int w = owner.wave;
                float aero[4] = {};
                warp.aerosol(records, base, owner.sample, w, aero);
                light = shade_slim(point, warp.frame, src, aero, w);
                beta = block.extinction(point, w);
                midpoint = block.extinction(mid, w);
            }
            const float depth = prefix.advance<true>(lane, owner, mid.width6, beta, midpoint);
            if (owner.active)
                light.accumulate(point.ds, prior + depth, batch);
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float odd = __shfl_down_sync(0xffffffffu, batch[k], SampleLane::half_width);
            if (lane < TW)
                kah(rad[k], correction[k], batch[k] + odd);
        }
    }

    template <class Profile>
    __device__ __forceinline__ void integrate(const PathSegment &path, const Profile &profile, int64_t base) {
        PairedPrefix prefix;
        const auto ends = endpoint_profiles(path, profile, lane);
        float end_beta = 0.f;
        if (lane < TW) {
            prefix.left = block.extinction(ends.start, ends.start_st, lane);
            end_beta = block.extinction(ends.end, ends.end_st, lane);
        }
        const float prior = __shfl_up_sync(0xffffffffu, tau - tau_correction, SampleLane::half_width);
        float previous = path.start();
        for (int step0 = 0; step0 < nq; step0 += FAST_BATCH) {
            const int count = min(FAST_BATCH, nq - step0);
            const bool last = step0 + count == nq;
            previous = stage_batch(path, profile, step0, count, last, previous);
            consume_batch(prefix, prior, base + step0, count);
            if (last && lane < TW) {
                const auto &tail = warp.panels[count];
                const float depth = PairedPrefix::panel<true>(prefix.integral, tail.width6, prefix.left,
                                                             end_beta, block.extinction(tail, lane));
                kah(tau, tau_correction, depth);
            }
        }
    }

    // Boundary transmittance uses the independently prepared end columns.
    __device__ __forceinline__ void boundary(const float *values, int j, float f, const float *columns,
                                             float strato, int hit) {
        const float e = fmaf(f, values[(j + 1) * FW + lane], (1.f - f) * values[j * FW + lane]);
        const float depth = block.extinction(columns, strato, lane);
        const float light = e * (expf(-depth) * (float)hit);
#pragma unroll
        for (int k = 0; k < 4; ++k)
            rad[k] = fmaf(0.5f * light, warp.frame.pu[k], rad[k]);
    }
};

// Entry point sos_fast_slim, section 27.
//   Compiled when: LUT_ONLY undefined; FAST_VPROD_ON defined
//   Its section uses names of sections: 1 2 4 5 6 11 12 24 25 26
extern "C" __global__ void __launch_bounds__(FAST_THREADS, 5)
    sos_fast_slim(int cells, int nh, int nc, int nq, long long r0, int q0, int q1,
                  long long slim_base, const int64_t *__restrict__ cell_off,
                  const float *__restrict__ starts, const float *__restrict__ targets,
                  const float *__restrict__ dirs, const uint32_t *__restrict__ edge_off,
                  const PathEdge *__restrict__ edges, const uint16_t *__restrict__ lower,
                  const RayGeometry *__restrict__ ray_geometry, const int32_t *__restrict__ end_j,
                  const float *__restrict__ end_f, const float *__restrict__ end_col,
                  const uint8_t *__restrict__ hits, const float *__restrict__ gu,
                  const float *__restrict__ gw, const float *__restrict__ h,
                  const float *__restrict__ chi, const float *__restrict__ hr,
                  const float *__restrict__ ha, const float *__restrict__ ext,
                  const float *__restrict__ sun_h, int nsh, float height,
                  float mix, const float *__restrict__ src, const float *__restrict__ boundary,
                  const float *__restrict__ slim_aero, const float *__restrict__ profile_table,
                  int profile_mask, float air_surface, float *__restrict__ ray_rads
#ifdef STRATO
                  , const float *__restrict__ st_ext, const float *__restrict__ st_density,
                  const float *__restrict__ st_end_col, float st_center, float st_sigma, float st_norm
#endif
    ) {
    constexpr int warps = FAST_THREADS / 32;
    __shared__ SlimBlock block;
    __shared__ SlimWarp scratch[warps];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
#ifndef STRATO
    const float *st_ext = nullptr, *st_density = nullptr;
#endif
    const auto grid = block.stage({nh, nc, h, chi, hr, ha}, ext, st_ext, st_density, tid);

    // Return only after staging the block. Each remaining warp owns one ray.
    const int q = q0 + (int)blockIdx.x * warps + warp;
    if (q >= q1)
        return;
    const int64_t ray = r0 + q;
    const int cell = warp_cell_for_ray(cell_off, cells, ray, lane);
    const float *p = starts + 5 * (int64_t)cell, *d = dirs + 3 * ray;
    scratch[warp].prepare(targets + 9 * cell, d, lane);
    SlimRay state{block, scratch[warp], grid, p, d, src, slim_aero, mix, lane, nq, gu, gw};
    if (slim_aero) {
        const ProfileParams params{height, sun_h + nsh, profile_table, profile_mask, air_surface
#ifdef STRATO
                                   , st_center, st_sigma, st_norm
#endif
        };
        auto profile = slim_profile(params);
        const RaySegments segments{p, d, ray_geometry[ray], edges, edge_off[ray], edge_off[ray + 1], lower + ray};
        segments.visit(profile, false, lane, [&](uint32_t seg, const PathSegment &path) {
            state.integrate(path, profile, (seg - ray) * nq - slim_base);
        });
    }
    if (lane < TW) {
        if constexpr (K_BOUNDARY) {
            float strato = 0.f;
#ifdef STRATO
            strato = st_end_col[ray];
#endif
            state.boundary(boundary, end_j[ray], end_f[ray], end_col + NCOMP * ray, strato, hits[ray]);
        }
        auto *dst = reinterpret_cast<float4 *>(ray_rads) + (ray - r0) * TW + lane;
        *dst = make_float4(state.rad[0], state.rad[1], state.rad[2], state.rad[3]);
    }
}
#endif // FAST_VPROD_ON
#endif // !LUT_ONLY
