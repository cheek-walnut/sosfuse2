// One warp integrates one ray. SlimRay::stage_batch fills shared memory,
// then consume_batch shades even and odd nodes in parallel. Each lane
// carries one wavelength's optical depth and radiance across batches.
// See shade_slim for the four-corner sum and SlimWarp for aerosol lookup.

#include "common/config.cuh"
#include "common/geometry.cuh"
#include "common/panels.cuh"
#include "common/profiles.cuh"

namespace {

#ifdef SH_COMBINE
constexpr bool kCombinedSh = true;
#else
constexpr bool kCombinedSh = false;
#endif
constexpr int kSourceRows = ProfilePolicy::strato ? SRC_ROWS_ST : SRC_ROWS;

}  // namespace

// ============================================================================
// 1. Compact ray sample & frame projection
// ============================================================================

struct __align__(16) SlimPoint {
    float T[16], sw[4], trace[4];
    int cell[4];
    float prof[NCOMP];
    float st_prof;
    float ds;
    // Direct mode overwrites ir with a 2-bit live-row mask once densities are gathered.
    union {
        int ir;
        int live_rows;
    };
    float dens[4];
};
static_assert(sizeof(SlimPoint) == 160, "E_SLIMPOINT_LAYOUT");

// Prepared once per ray by lane 0.
struct SlimFrame {
    float pu[4], projected[9];
#ifdef SH_ANGLE_BINS
    float st, d0_n, d1_n;
#endif

    __device__ __forceinline__ void project(const float *target, const float *d) {
        float dl[3] = {};
#pragma unroll
        for (int j = 0; j < 3; ++j) {
#pragma unroll
            for (int k = 0; k < 3; ++k)
                dl[j] = fmaf(target[3 * k + j], d[k], dl[j]);
            pu[j] = fmaf(-dl[j], dl[j], 1.f);
        }
        pu[3] = -dl[0] * dl[2];
#pragma unroll
        for (int k = 0; k < 3; ++k)
            for (int row = 0; row < 3; ++row)
                projected[3 * k + row] = fmaf(-dl[row], d[k], target[3 * k + row]);
#ifdef SH_ANGLE_BINS
        st = sqrtf(fmaf(d[0], d[0], d[1] * d[1]));
        const float inv_st = st > 1e-12f ? 1.f / st : 0.f;
        d0_n = d[0] * inv_st;
        d1_n = d[1] * inv_st;
#endif
    }
};

struct SlimNode {
    float t, height, phi;
};

__device__ __forceinline__ SlimNode point_slim(SlimPoint &s, const float *p, const float *d,
                                               const SlimFrame &frame, const PathSegment &path,
                                               float gu, float gw, const float *hgrid, int nh,
                                               const float *chi, int nc) {
    const PathCell cell = path_cell(p, d, path, gu, hgrid, nh, chi, nc);
    const float cx = cell.point.cx, sx = cell.point.sx;
    s.ds = (2.f * path.length) * ((path.lower ? gu : 1.f - gu) * gw);
    float phi = 0.f;
#ifdef SH_ANGLE_BINS
    const float cp = frame.st > 1e-12f ? clip(fmaf(frame.d0_n, cx, frame.d1_n * sx), -1.f, 1.f) : 1.f;
    phi = acosf(cp) * (SH_ANGLE_BINS / (float)PI);
#endif
    point_stencil(s, cell, hgrid, chi, nc);
    const float angle = cell.angle;
    // Use cylindrical ratio directly inside the chi grid; fall back to trig only when clamped.
    float sn, cc;
    if (angle >= chi[0] && angle <= chi[nc - 1]) {
        const float inv_radius =
            1.f / sqrtf(fmaf(cell.point.z, cell.point.z, cell.point.rho * cell.point.rho));
        sn = cell.point.rho * inv_radius;
        cc = cell.point.z * inv_radius;
    } else {
        const float endpoint = angle < chi[0] ? chi[0] : chi[nc - 1];
        sn = sinf(endpoint);
        cc = cosf(endpoint);
    }
    float kk[9];
#pragma unroll
    for (int row = 0; row < 3; ++row) {
        const float bx = frame.projected[row], by = frame.projected[3 + row],
                    bz = frame.projected[6 + row];
        const float radial = fmaf(bx, cx, by * sx);
        kk[3 * row] = fmaf(bz, sn, -cc * radial);
        kk[3 * row + 1] = fmaf(bx, sx, -by * cx);
        kk[3 * row + 2] = fmaf(bz, cc, sn * radial);
    }
    rotation_tensor<true>(s.T, kk);
    return {cell.point.x, cell.point.h, phi};
}

// ============================================================================
// 2. Fast profile & trace-blending arithmetic (PTX fastmath vs exact FP32)
// ============================================================================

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

// Keep exponent separate so small differences of large log2 values keep precision.
struct SplitLog {
    float exponent, fraction;
    __device__ __forceinline__ explicit SplitLog(float value) {
        const int bits = __float_as_int(value);
        exponent = (float)((bits >> 23) - 127);
        fraction = __log2f(__int_as_float((bits & 0x007fffff) | 0x3f800000));
    }
};
#else
// FP32 natural log for normal positive inputs (peak host error 1.38 ULP).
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

// FP32 exponential for x in (-85, 0] (peak host error 1.28 ULP).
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

__device__ __forceinline__ auto slim_profile(const ProfileParams &p) {
#ifdef LAYERED_AIR
    return p;
#elif SLIM_FASTMATH
    return FastProfileParams{1.f / p.height, p.aer2,       p.table,        p.mask,
                             1.f / p.air_surface, p.st_center, 1.f / p.st_sigma, 1.f / p.st_norm};
#else
    return p;
#endif
}

// Log-space ratio of geometric to arithmetic trace mean across the four corners.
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

// ============================================================================
// 3. Angular B-spline aerosol lookup (active when SH_ANGLE_BINS is defined)
// ============================================================================

#ifdef SH_ANGLE_BINS
constexpr int SH_NODES = SH_ANGLE_BINS + 3;  // one ghost knot on either end
#ifndef SH_SPLINE_TAPS
#define SH_SPLINE_TAPS 4
#endif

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

struct __align__(16) ShFootprint {
    const float *row[4];
    float phi_w[4];
};

#if K_PHASE == 2
static __device__ const float
    sh_zero_stencil[((SH_SPLINE_TAPS - 1) * SH_NODES + SH_SPLINE_TAPS) * FAST_WAVE_STRIDE] = {};
#endif

__device__ __forceinline__ void sh_footprint(ShFootprint &out, const SlimPoint &pt, float node_h,
                                             const float *const *cells, int theta_knot,
                                             float angle) {
    const ShSpline phi(angle);
    const int offset = (theta_knot * SH_NODES + phi.knot) * FAST_WAVE_STRIDE;
    const bool out_sup = outside_support(node_h, false);
#if K_PHASE == 2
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

// ============================================================================
// 4. Tensor shading at a quadrature point
// ============================================================================

struct SlimGrid {
    int nh, nc;
    const float *h, *chi, *hr, *ha;

    template <class Profile>
    __device__ __forceinline__ void densities(SlimPoint &point, float height,
                                              const Profile &profile) const {
        const int ir = point.ir;
#ifdef LAYERED_AIR
        point.dens[0] = point.dens[1] = support_value(height, profile.layer_air, true);
#else
        (void)profile;
        point.dens[0] = support_value(height, hr[ir], true);
        point.dens[1] = support_value(height, hr[ir + 1], true);
#endif
        if constexpr (kCombinedSh) {
            point.dens[2] = point.dens[3] = 0.f;
        } else {
            point.dens[2] = 0.5f * ha[ir];
            point.dens[3] = 0.5f * ha[ir + 1];
        }
    }
};

// Fold isotropic depolarisation mixing into the 4x4 rotation matrix once for all wavelengths.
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

// Sparse direct queries read the component-major solver source in place;
// larger passes pack the four Rayleigh moments into one float4 per (cell, wave).
__device__ __forceinline__ void slim_moments(const float *src, int cell, int w, float *rm) {
#if K_PHASE == 2 && !defined(SH_ANGLE_BINS)
#pragma unroll
    for (int k = 0; k < 4; ++k)
        rm[k] = src[((int64_t)cell * kSourceRows + k) * FW + w];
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
        const float half =
            kCombinedSh ? 0.5f * aero[c] : aero[c] * (c < 2 ? density.z : density.w);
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

// ============================================================================
// 5. Block cache, warp scratch, ray integrator, and kernel entry point
// ============================================================================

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

    // Each thread redirects its private pointer. The barrier in stage()
    // publishes all the copies together before a warp can start its ray.
    static __device__ __forceinline__ void cache_axis(const float *&axis, float *cache, int n, int tid) {
        if (n > capacity)
            return;
        for (int i = tid; i < n; i += FAST_THREADS)
            cache[i] = axis[i];
        axis = cache;
    }

    __device__ __forceinline__ SlimGrid stage(SlimGrid grid, const float *coeff,
                                              const float *st_ext, const float *st_density,
                                              int tid) {
        for (int i = tid; i < NCOMP * FW; i += FAST_THREADS)
            ext[i / FW][i % FW] = coeff[i];
        if constexpr (ProfilePolicy::strato) {
            if (tid < FW)
                ext[NCOMP][tid] = st_ext[tid];
        }
#ifndef SH_ANGLE_BINS
        if (tid < 32) {
            const auto mask = LayerMask::from_grid(grid.nh, tid, grid.hr, grid.ha, st_density);
            if (tid == 0)
                live = mask;
        }
#endif
        cache_axis(grid.h, h, grid.nh, tid);
#ifndef LAYERED_AIR
        cache_axis(grid.hr, hr, grid.nh, tid);
#endif
#ifndef STRATO
        cache_axis(grid.ha, ha, grid.nh, tid);
#endif
        cache_axis(grid.chi, chi, grid.nc, tid);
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
        return extinction(point.prof, point_strato_prof(point), w);
    }
};

struct SlimWarp {
    alignas(16) SlimFrame frame;  // shade_slim reads frame.pu as float4
    PanelSample panels[FAST_BATCH + 1];
    SlimPoint points[FAST_BATCH];

    // Both paths resolve a node once, then read four corners per wavelength.
#ifdef SH_ANGLE_BINS
    // sh_direction_table supplies one table per cell. All nodes share theta.
    int theta_knot;
    float4 theta_weights;
    ShFootprint footprint[FAST_BATCH];

    __device__ __forceinline__ void prepare_angle(const float *d) {
        const ShSpline theta(atan2f(frame.st, d[2]) * (SH_ANGLE_BINS / PI));
        theta_knot = theta.knot;
        theta_weights = make_float4(theta.w[0], theta.w[1], theta.w[2], theta.w[3]);
    }

    __device__ __forceinline__ void locate(const SlimBlock &, const float *tables, int i, SlimNode node) {
        sh_footprint(footprint[i], points[i], node.height,
                     reinterpret_cast<const float *const *>(tables), theta_knot, node.phi);
    }

    __device__ __forceinline__ void aerosol(const float *, int64_t, int i, int w, float *values) const {
        sh_corners(footprint[i], theta_weights, w, values);
    }
#else
    // Direct producer layout is [node][corner][padded wavelength]. Each bit
    // selects two corners. Reuse ir only after SlimGrid::densities reads it.
    __device__ __forceinline__ void prepare_angle(const float *) {}

    __device__ __forceinline__ void locate(const SlimBlock &block, const float *, int i, SlimNode node) {
        const int ir = points[i].ir;
        const bool supported = !outside_support(node.height, false);
        const int low = supported && block.live.contains(ir);
        const int high = supported && block.live.contains(ir + 1);
        points[i].live_rows = low | (high << 1);
    }

    __device__ __forceinline__ void aerosol(const float *records, int64_t base,
                                            int i, int w, float *values) const {
#ifndef LAYERED_AIR
        // Shell pieces have no stored node numbers and no aerosol.
        const int flags = points[i].live_rows;
#pragma unroll
        for (int c = 0; c < 4; ++c)
            if (flags & (1 << (c / 2)))
                values[c] = records[((base + i) * 4 + c) * AERO_W + w];
#endif
    }
#endif

    __device__ __forceinline__ void prepare(const float *target, const float *d, int lane) {
        if (lane == 0) {
            frame.project(target, d);
            prepare_angle(d);
        }
        __syncwarp();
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
                                                 int step0, int count, bool last,
                                                 float previous) const {
        __syncwarp();  // previous batch reads have finished
        SlimNode sample{};
        if (lane < count) {
            SlimPoint &point = warp.points[lane];
            const int step = step0 + lane;
            sample = point_slim(point, p, d, warp.frame, path, gu[step], gw[step], grid.h, grid.nh,
                                grid.chi, grid.nc);
            mix_slim(point, warp.frame, mix);
            grid.densities(point, sample.height, profile);
            warp.locate(block, records, lane, sample);
        }
        const auto bounds = panel_bounds(path, lane, count, last, sample.t, previous);
        float mid_h = 0.f;
        if (bounds.active) {
            mid_h = path.height(bounds.midpoint());
            warp.panels[lane].width6 = path.width(bounds.left, bounds.right) * (1.f / 6.f);
        }
        // Lower half evaluates node profiles; upper half evaluates midpoint profiles in parallel.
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

    __device__ __forceinline__ void consume_batch(PairedPrefix &prefix, float prior, int64_t base,
                                                  int count) {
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
            if (lane < FW)
                kah(rad[k], correction[k], batch[k] + odd);
        }
    }

    template <class Profile>
    __device__ __forceinline__ void integrate(const PathSegment &path, const Profile &profile,
                                              int64_t base) {
        PairedPrefix prefix;
        const auto ends = endpoint_profiles(path, profile, lane);
        float end_beta = 0.f;
        if (lane < FW) {
            prefix.left = block.extinction(ends.start, ends.start_st, lane);
            end_beta = block.extinction(ends.end, ends.end_st, lane);
        }
        const float prior =
            __shfl_up_sync(0xffffffffu, tau - tau_correction, SampleLane::half_width);
        float previous = path.start();
        for (int step0 = 0; step0 < nq; step0 += FAST_BATCH) {
            const int count = min(FAST_BATCH, nq - step0);
            const bool last = step0 + count == nq;
            previous = stage_batch(path, profile, step0, count, last, previous);
            consume_batch(prefix, prior, base + step0, count);
            if (last && lane < FW) {
                const auto &tail = warp.panels[count];
                const float depth = PairedPrefix::panel<true>(
                    prefix.integral, tail.width6, prefix.left, end_beta,
                    block.extinction(tail, lane));
                kah(tau, tau_correction, depth);
            }
        }
    }

    __device__ __forceinline__ void boundary(const float *values, int j, float f,
                                             const float *columns, float strato, int hit) {
        const float e = fmaf(f, values[(j + 1) * FW + lane], (1.f - f) * values[j * FW + lane]);
        const float depth = block.extinction(columns, strato, lane);
        const float light = e * (expf(-depth) * (float)hit);
#pragma unroll
        for (int k = 0; k < 4; ++k)
            rad[k] = fmaf(0.5f * light, warp.frame.pu[k], rad[k]);
    }
};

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
                  const float *__restrict__ sun_h, int nsh, float height, float mix,
                  const float *__restrict__ src, const float *__restrict__ boundary,
                  const float *__restrict__ slim_aero, const float *__restrict__ profile_table,
                  int profile_mask, float air_surface, float *__restrict__ ray_rads
#ifdef STRATO
                  , const float *__restrict__ st_ext, const float *__restrict__ st_density,
                  const float *__restrict__ st_end_col, float st_center, float st_sigma,
                  float st_norm
#endif
    ) {
    constexpr int warps = FAST_THREADS / 32;
    __shared__ SlimBlock block;
    __shared__ SlimWarp scratch[warps];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
#ifndef STRATO
    const float *st_ext = nullptr, *st_density = nullptr, *st_end_col = nullptr;
    constexpr float st_center = 0.f, st_sigma = 1.f, st_norm = 1.f;
#endif
    const auto grid = block.stage({nh, nc, h, chi, hr, ha}, ext, st_ext, st_density, tid);

    const int q = q0 + (int)blockIdx.x * warps + warp;
    if (q >= q1)
        return;
    const int64_t ray = r0 + q;
    const int cell = warp_cell_for_ray(cell_off, cells, ray, lane);
    const float *p = starts + 5 * (int64_t)cell, *d = dirs + 3 * ray;
    scratch[warp].prepare(targets + 9 * cell, d, lane);
    SlimRay state{block, scratch[warp], grid, p, d, src, slim_aero, mix, lane, nq, gu, gw};
    if (slim_aero) {
        const ProfileParams params{height, sun_h + nsh, profile_table, profile_mask, air_surface,
                                   st_center, st_sigma, st_norm};
        auto profile = slim_profile(params);
        const RaySegments segments{p,          d,          ray_geometry[ray], edges,
                                   edge_off[ray], edge_off[ray + 1], lower + ray};
        segments.visit(profile, false, lane, [&](uint32_t seg, const PathSegment &path) {
            state.integrate(path, profile, (seg - ray) * nq - slim_base);
        });
    }
    if (lane < FW) {
        if constexpr (K_BOUNDARY) {
            const float strato = ProfilePolicy::strato ? st_end_col[ray] : 0.f;
            state.boundary(boundary, end_j[ray], end_f[ray], end_col + NCOMP * ray, strato,
                           hits[ray]);
        }
        auto *dst = reinterpret_cast<float4 *>(ray_rads) + (ray - r0) * FW + lane;
        *dst = make_float4(state.rad[0], state.rad[1], state.rad[2], state.rad[3]);
    }
}
