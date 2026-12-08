// Refracted direct sunlight and curved observer rays in single precision.
// One thread integrates one ray at one spectral lane. The lanes of a ray are adjacent,
// so they read the same table rows and source coefficients. Ray constants, interval
// endpoints and their orientation flags are the device arrays of the straight transport.
#if FW == 15
#define REFR_LANES 16
#else
#define REFR_LANES FW
#endif
#define REFR_PROBES 16
#define REFR_ROOT_STEPS 12

#if FW == 15
__device__ __forceinline__ int refr_lane0() {
    return (threadIdx.x & 31) & ~15;
}
__device__ __forceinline__ unsigned refr_lane_mask() {
    return 0x7fffu << refr_lane0();
}
#endif

// Direct-beam fields on (height, x) for every distinct wavelength of the launch:
// bending angle, dilution and the change of six optical columns from the straight table.
struct RefrSun {
    const float *height, *root_height, *shift, *fields;
    int nh, nx, bias;
    float inverse_step;
    const float *base_h, *base, *base_st;
    int bh, bx;

    // Table row below h. The first guess is exact on the uniform part of the height axis.
    __device__ int row(float h) const {
        int i = min(nh - 2, max(0, (int)(h * inverse_step) + bias));
        while (i > 0 && height[i] > h)
            --i;
        while (i < nh - 2 && height[i + 1] <= h)
            ++i;
        return i;
    }
    // Wavelength-independent part of the refracted ground-grazing solar limb cosine.
    __device__ __forceinline__ void limb_geom(float h, int &lo, float &vlim, float &ar) const {
        lo = row(fminf(h, height[nh - 1]));
        ar = (sqrtf(h) - root_height[lo]) / (root_height[lo + 1] - root_height[lo]);
        vlim = -sqrtf(h * (12742.f + h)) / (6371.f + h);
    }
    __device__ __forceinline__ float limb_from(int lo, float vlim, float ar) const {
        return vlim + shift[lo] + ar * (shift[lo + 1] - shift[lo]);
    }
    // Cosine of the refracted ground-grazing solar direction seen from height h.
    __device__ float limb(float h, int lo) const {
        const float ar = (sqrtf(h) - root_height[lo]) / (root_height[lo + 1] - root_height[lo]);
        return limb_from(lo, -sqrtf(h * (12742.f + h)) / (6371.f + h), ar);
    }
    __device__ __forceinline__ float irradiance_lit(float mu, float edge, int lo, float a, int i_base,
                                                    float fh, const ExtinctionParams &optics, int wave,
                                                    float &bend) const {
        const float x = sqrtf(fminf(1.f, fmaxf(0.f, (mu - edge) / (1.f - edge))));
        const float v = x * (float)(nx - 1);
        const int j = min(nx - 2, (int)v);
        const float b = (v * v - (float)(j * j)) / (float)(2 * j + 1);
        const float *low = fields + 8 * ((int64_t)lo * nx + j), *high = low + 8 * nx;
        float f[8];
#pragma unroll
        for (int k = 0; k < 8; ++k)
            f[k] = (1.f - a) * ((1.f - b) * low[k] + b * low[k + 8]) +
                   a * ((1.f - b) * high[k] + b * high[k + 8]);
        bend = f[0];
        const float v0 = x * (float)(bx - 1);
        const int j0 = min(bx - 2, (int)v0);
        const float fx = v0 - (float)j0;
        float od = 0.f;
#pragma unroll
        for (int k = 0; k < NCOMP + (int)ProfilePolicy::strato; ++k) {
            const int stride = k == NCOMP ? 1 : NCOMP;
            const float *p = (k == NCOMP ? base_st : base + k) + (i_base * bx + j0) * stride;
            float col = ((1.f - fh) * (1.f - fx)) * p[0] + (fh * (1.f - fx)) * p[bx * stride];
            col += ((1.f - fh) * fx) * p[stride];
            col += (fh * fx) * p[(bx + 1) * stride];
            od += fmaxf(0.f, col + f[k + 2]) *
                  (k == NCOMP ? optics.st_ext[wave] : optics.ext[k * FW + wave]);
        }
        return f[1] * expf(-od);
    }
    __device__ float irradiance(float h, float mu, const ExtinctionParams &optics, int wave,
                                float &bend) const {
        h = fminf(fmaxf(0.f, h), height[nh - 1]);
        int lo;
        float vlim, ar;
        limb_geom(h, lo, vlim, ar);
        const float edge = limb_from(lo, vlim, ar);
        bend = 0.f;
        if (mu < edge)
            return 0.f;
        const float a = (h - height[lo]) / (height[lo + 1] - height[lo]);
        const int i_base = search(base_h, bh, h);
        const float fh = (h - base_h[i_base]) / (base_h[i_base + 1] - base_h[i_base]);
        return irradiance_lit(mu, edge, lo, a, i_base, fh, optics, wave, bend);
    }
};

// Knots of one view path at one wavelength: distance along the straight equal-height ray,
// arc shift, direction turn, length stretch and refractive index.
struct RefrKnot {
    float arc, turn, stretch, n;
};
struct RefrCurve {
    const float *rows;
    int count, first_row;

    __device__ __forceinline__ int locate(float t, int height_row, float &f) const {
        // The knots follow the height axis, so the table row of the point locates the interval.
        // Every call searches from its own estimate; no position is carried between calls.
        int i = min(count - 2, max(0, height_row - first_row));
        while (i > 0 && rows[5 * i] > t)
            --i;
        while (i < count - 2 && rows[5 * (i + 1)] <= t)
            ++i;
        const float t0 = rows[5 * i], t1 = rows[5 * (i + 1)];
        f = (t - t0) / (t1 - t0);
        return i;
    }
    __device__ __forceinline__ RefrKnot at(float t, int height_row) const {
        if (!count)
            return {0.f, 0.f, 1.f, 1.f};
        const float *last = rows + 5 * (count - 1);
        if (count == 1 || t <= rows[0])
            return {rows[1], rows[2], rows[3], rows[4]};
        if (t >= last[0])
            return {last[1], last[2], last[3], last[4]};
        float f;
        const float *a = rows + 5 * locate(t, height_row, f), *b = a + 5;
        return {a[1] + f * (b[1] - a[1]), a[2] + f * (b[2] - a[2]), a[3] + f * (b[3] - a[3]),
                a[4] + f * (b[4] - a[4])};
    }
    __device__ __forceinline__ float at_field(float t, int height_row, int col, float fallback) const {
        if (!count)
            return fallback;
        const float *last = rows + 5 * (count - 1);
        if (count == 1 || t <= rows[0])
            return rows[col];
        if (t >= last[0])
            return last[col];
        float f;
        const float *a = rows + 5 * locate(t, height_row, f);
        return a[col] + f * (a[col + 5] - a[col]);
    }
};

__device__ __forceinline__ void refr_rotate(const float *axis, float angle, const float *v, float *out) {
    // Rodrigues rotation; 2 sin^2(a/2) keeps the small-angle term.
    const float c[3] = {axis[1] * v[2] - axis[2] * v[1], axis[2] * v[0] - axis[0] * v[2],
                        axis[0] * v[1] - axis[1] * v[0]};
    const float cc[3] = {axis[1] * c[2] - axis[2] * c[1], axis[2] * c[0] - axis[0] * c[2],
                         axis[0] * c[1] - axis[1] * c[0]};
    const float s = sinf(angle), half = sinf(.5f * angle), versine = 2.f * half * half;
    for (int k = 0; k < 3; ++k)
        out[k] = v[k] + s * c[k] + versine * cc[k];
}

__device__ __forceinline__ float refr_rotate_z(const float *axis, float angle, const float *v) {
    const float cx = axis[1] * v[2] - axis[2] * v[1];
    const float cy = axis[2] * v[0] - axis[0] * v[2];
    const float cz = axis[0] * v[1] - axis[1] * v[0];
    const float ccz = axis[0] * cy - axis[1] * cx;
    const float s = sinf(angle), half = sinf(.5f * angle), versine = 2.f * half * half;
    return v[2] + s * cz + versine * ccz;
}

__device__ __forceinline__ void refr_rotation_matrix(const float *axis, float angle, float *R) {
    // Row-major Rodrigues matrix I + s K + v K^2; yields I when axis is zero (zenith ray).
    const float s = sinf(angle), half = sinf(.5f * angle), v = 2.f * half * half;
    const float ax = axis[0], ay = axis[1], az = axis[2];
    const float axx = ax * ax, ayy = ay * ay, azz = az * az;
    const float axy = ax * ay, axz = ax * az, ayz = ay * az;
    R[0] = 1.f - v * (ayy + azz);
    R[1] = v * axy - s * az;
    R[2] = v * axz + s * ay;
    R[3] = v * axy + s * az;
    R[4] = 1.f - v * (axx + azz);
    R[5] = v * ayz - s * ax;
    R[6] = v * axz - s * ay;
    R[7] = v * ayz + s * ax;
    R[8] = 1.f - v * (axx + ayy);
}

// One ray: origin row [x, y, z, height, radius], direction and its view curve.
struct RefrRay {
    const float *p, *d;
    float axis[3];
    RefrCurve curve;
    RefrSun sun;
};
struct RefrPlace {
    float t, h, z, rho, cx, sx;
    int row;
    RefrKnot knot;
};
// Height at distance t along the straight equal-height ray from the difference of squared radii,
// which stays exact where the radius itself has no digits left for the altitude.
__device__ __forceinline__ float refr_height(const PathSegment &path, float t) {
    const float diff = t * (2.f * path.ray.pd + t);
    const float r = sqrtf(fmaf(path.r0, path.r0, diff));
    return clip(path.h0 + diff / (r + path.r0), 0.f, TOP_KM);
}
// Position at signed fraction x of a segment.
__device__ __forceinline__ RefrPlace refr_place(const RefrRay &ray, const PathSegment &path, float x) {
    RefrPlace q;
    q.t = path.distance(x);
    q.h = refr_height(path, q.t);
    q.row = ray.sun.row(fminf(q.h, ray.sun.height[ray.sun.nh - 1]));
    q.knot = ray.curve.at(q.t, q.row);
    float v[3] = {fmaf(q.t, ray.d[0], ray.p[0]), fmaf(q.t, ray.d[1], ray.p[1]),
                  fmaf(q.t, ray.d[2], ray.p[2])};
    if (ray.curve.count) {
        float w[3];
        refr_rotate(ray.axis, q.knot.arc, v, w);
        v[0] = w[0], v[1] = w[1], v[2] = w[2];
    }
    q.rho = hypotf(v[0], v[1]);
    q.z = v[2];
    q.cx = q.rho > 1e-12f ? v[0] / q.rho : 1.f;
    q.sx = q.rho > 1e-12f ? v[1] / q.rho : 0.f;
    return q;
}
// Solar cosine minus the refracted limb cosine: positive where the direct beam arrives.
__device__ __forceinline__ float refr_gap(const RefrRay &ray, const PathSegment &path, float x) {
    const float t = path.distance(x);
    const float h = refr_height(path, t);
    int lo;
    float vlim, ar;
    ray.sun.limb_geom(h, lo, vlim, ar);
    float z;
    if (ray.curve.count) {
        const float v[3] = {fmaf(t, ray.d[0], ray.p[0]), fmaf(t, ray.d[1], ray.p[1]),
                            fmaf(t, ray.d[2], ray.p[2])};
        z = refr_rotate_z(ray.axis, ray.curve.at_field(t, lo, 1, 0.f), v);
    } else {
        z = fmaf(t, ray.d[2], ray.p[2]);
    }
    return z / (6371.f + h) - ray.sun.limb_from(lo, vlim, ar);
}
// Bracketed secant (Anderson-Bjorck) with bisection fallback for a limb crossing in [lo, hi].
__device__ __forceinline__ float refr_find_root(const RefrRay &ray, const PathSegment &path,
                                                float lo, float hi, float g_lo, float g_hi, bool bright) {
    if (g_lo == 0.f)
        return lo;
    if (g_hi == 0.f)
        return hi;
    float w_lo = g_lo, w_hi = g_hi;
    int last_side = 0;
    for (int step = 0; step < REFR_ROOT_STEPS; ++step) {
        const float width = hi - lo;
        if (width <= 5e-7f)
            break;
        float mid = .5f * (lo + hi);
        if (step < 8 || (step & 1) == 1) {
            const float denom = w_lo - w_hi;
            if (denom != 0.f) {
                const float cand = lo + width * (w_lo / denom);
                if (cand > lo && cand < hi)
                    mid = cand;
            }
        }
        const float g_mid = refr_gap(ray, path, mid);
        if (g_mid == 0.f)
            return mid;
        if ((g_mid >= 0.f) == bright) {
            if (last_side == -1) {
                const float factor = g_lo != 0.f ? 1.f - g_mid / g_lo : .5f;
                w_hi *= factor > 0.f ? factor : .5f;
            }
            lo = mid;
            g_lo = w_lo = g_mid;
            last_side = -1;
        } else {
            if (last_side == 1) {
                const float factor = g_hi != 0.f ? 1.f - g_mid / g_hi : .5f;
                w_lo *= factor > 0.f ? factor : .5f;
            }
            hi = mid;
            g_hi = w_hi = g_mid;
            last_side = 1;
        }
    }
    const float denom = g_lo - g_hi;
    if (denom != 0.f) {
        const float cand = lo + (hi - lo) * (g_lo / denom);
        if (cand >= lo && cand <= hi)
            return cand;
    }
    return .5f * (lo + hi);
}
template <bool Shared>
__device__ __forceinline__ float refr_beta_eval(const RefrRay &ray, const PathSegment &path, float x,
                                                const ExtinctionParams &optics, int w, bool support) {
#if FW == 15
    if constexpr (Shared) {
        const unsigned lane_mask = refr_lane_mask();
        const int lane0 = refr_lane0();
        float prof[NCOMP] = {}, stprof = 0.f;
        if (w == 0) {
            const float h = support ? path.height(x) : refr_height(path, path.distance(x));
            profile_at(h, optics.profile, prof, stprof);
        }
#pragma unroll
        for (int k = 0; k < NCOMP; ++k)
            prof[k] = __shfl_sync(lane_mask, prof[k], lane0);
        if constexpr (ProfilePolicy::strato)
            stprof = __shfl_sync(lane_mask, stprof, lane0);
        return extinction_at(prof, stprof, optics, w);
    }
#endif
    const float t = path.distance(x);
    const float h_raw = refr_height(path, t);
    const float h = support ? support_height(h_raw, path.above) : h_raw;
    float prof[NCOMP], stprof = 0.f;
    profile_at(h, optics.profile, prof, stprof);
    float b = extinction_at(prof, stprof, optics, w);
    if (ray.curve.count)
        b *= ray.curve.at_field(t, ray.sun.row(fminf(h_raw, ray.sun.height[ray.sun.nh - 1])), 3, 1.f);
    return b;
}
__device__ __forceinline__ float refr_phase(float u, float aerosol_g, const float *asca, int w) {
    if constexpr (ProfilePolicy::tropo_mie)
        return tropo_phase(u, w, asca + FW);
    return hg(u, aerosol_g);
}

struct RefrMedium {
    int nq;
    const float *u, *wu;
    int nh, nc;
    const float *h, *chi, *hr, *ha, *aa, *bb, *dd, *ext, *asca, *gm;
    const int64_t *goff;
    const float *gdir, *gval;
    float aerosol_g, mix;
    const float *st_sca, *st_chi, *st_density, *src, *combined;
    bool cells, skip_thin;
};
struct RefrSum {
    float total[4], error[4], tau, tc;
};

// Simpson optical depth on a direct-only segment proven dark everywhere (no scattering contribution).
template <bool Shared>
__device__ __noinline__ void refr_dark_tau(RefrSum &sum, const RefrRay &ray, const PathSegment &path,
                                           const RefrMedium &m, const ExtinctionParams &optics, int w) {
    if (!(path.length > 0.f))
        return;
    float x0 = path.start(), b0 = refr_beta_eval<Shared>(ray, path, x0, optics, w, true), acc = 0.f;
    for (int step = 0; step < m.nq; ++step) {
        const float x = path.node(m.u[step]);
        const float b1 = refr_beta_eval<Shared>(ray, path, x, optics, w, false);
        const float bm = refr_beta_eval<Shared>(ray, path, .5f * (x0 + x), optics, w, true);
        acc += (path.width(x0, x) / 6.f) * ((b0 + b1) + 4.f * bm);
        b0 = b1;
        x0 = x;
    }
    const float x1 = path.end();
    const float b1_end = refr_beta_eval<Shared>(ray, path, x1, optics, w, true);
    const float bm_end = refr_beta_eval<Shared>(ray, path, .5f * (x0 + x1), optics, w, true);
    acc += (path.width(x0, x1) / 6.f) * ((b0 + b1_end) + 4.f * bm_end);
    kah(sum.tau, sum.tc, acc);
}

// Gauss nodes between fractions xa < xb of one geometric segment. The Simpson optical depth,
// node placement and weights are those of the straight transport on the shortened segment.
// Shared = true is entered only when FW == 15, the ray is straight, and all 15 lanes share (xa, xb).
template <bool Shared>
__device__ __noinline__ void refr_segment(RefrSum &sum, const RefrRay &ray, const PathSegment &whole,
                                          float xa, float xb, const float *B0, const float *dl,
                                          const float *pu, const RefrMedium &m,
                                          const ExtinctionParams &optics, int w) {
    PathSegment path = whole;
    path.length = whole.length * (xb - xa);
    if (!(path.length > 0.f))
        return;
    path.anchor = whole.distance(whole.lower ? xa : xb);
    const int ii[4] = {0, 1, 2, 0}, jj[4] = {0, 1, 2, 2};
    constexpr int stride = ProfilePolicy::strato ? SRC_ROWS_ST : SRC_ROWS;
    const bool curved = Shared ? false : (ray.curve.count > 0);
#if FW == 15
    const unsigned lane_mask = Shared ? refr_lane_mask() : 0u;
    const int lane0 = Shared ? refr_lane0() : 0;
#endif
    float x0 = path.start(), b0 = refr_beta_eval<Shared>(ray, path, x0, optics, w, true), acc = 0.f;
    for (int step = 0; step < m.nq; ++step) {
        const float gu = m.u[step], x = path.node(gu);
        RefrPlace q = {};
        PointData s;
        float stprof = 0.f;
        float d_buf[3], B_buf[9];
        const float *dp = ray.d, *Bp = B0;
        float b1 = 0.f, bm = 0.f;
#if FW == 15
        int sun_lo = 0, sun_ibase = 0;
        float sun_mu = 0.f, sun_vlim = 0.f, sun_ar = 0.f, sun_a = 0.f, sun_fh = 0.f;
        if constexpr (Shared) {
            float mprof[NCOMP] = {}, mstprof = 0.f;
            float nprof[NCOMP] = {}, nstprof = 0.f;
            if (w == 0) {
                q.t = path.distance(x);
                q.h = refr_height(path, q.t);
                const float vx = fmaf(q.t, ray.d[0], ray.p[0]);
                const float vy = fmaf(q.t, ray.d[1], ray.p[1]);
                q.z = fmaf(q.t, ray.d[2], ray.p[2]);
                q.rho = hypotf(vx, vy);
                q.cx = q.rho > 1e-12f ? vx / q.rho : 1.f;
                q.sx = q.rho > 1e-12f ? vy / q.rho : 0.f;
                if constexpr (K_FIRST) {
                    sun_mu = q.z / (6371.f + q.h);
                    const float hc = fminf(fmaxf(0.f, q.h), ray.sun.height[ray.sun.nh - 1]);
                    ray.sun.limb_geom(hc, sun_lo, sun_vlim, sun_ar);
                    sun_a = (hc - ray.sun.height[sun_lo]) /
                            (ray.sun.height[sun_lo + 1] - ray.sun.height[sun_lo]);
                    sun_ibase = search(ray.sun.base_h, ray.sun.bh, hc);
                    sun_fh = (hc - ray.sun.base_h[sun_ibase]) /
                             (ray.sun.base_h[sun_ibase + 1] - ray.sun.base_h[sun_ibase]);
                }
                if (!m.cells)
                    profile_at(q.h, optics.profile, nprof, nstprof);
                profile_at(path.height(.5f * (x0 + x)), optics.profile, mprof, mstprof);
            }
            q.h = __shfl_sync(lane_mask, q.h, lane0);
            q.cx = __shfl_sync(lane_mask, q.cx, lane0);
            q.sx = __shfl_sync(lane_mask, q.sx, lane0);
            if constexpr (K_FIRST) {
                sun_mu = __shfl_sync(lane_mask, sun_mu, lane0);
                sun_lo = __shfl_sync(lane_mask, sun_lo, lane0);
                sun_vlim = __shfl_sync(lane_mask, sun_vlim, lane0);
                sun_ar = __shfl_sync(lane_mask, sun_ar, lane0);
                sun_a = __shfl_sync(lane_mask, sun_a, lane0);
                sun_ibase = __shfl_sync(lane_mask, sun_ibase, lane0);
                sun_fh = __shfl_sync(lane_mask, sun_fh, lane0);
            }
            if (m.cells) {
                q.rho = __shfl_sync(lane_mask, q.rho, lane0);
                q.z = __shfl_sync(lane_mask, q.z, lane0);
                const PathPoint pt = {x, q.h, q.rho, q.z, q.cx, q.sx};
                const PathSegment unused = {};
                const float st = sqrtf(fmaxf(0.f, 1.f - dp[2] * dp[2]));
                point<true>(s, nullptr, dp, Bp, dl, st, unused, 0.f, 0.f, m.h, m.nh, m.chi, m.nc,
                            optics.profile, nullptr, 0, nullptr, 0, true, nullptr, &pt);
#ifdef STRATO
                stprof = s.st_prof;
#endif
            } else {
                s.h = q.h;
#pragma unroll
                for (int k = 0; k < NCOMP; ++k)
                    s.prof[k] = __shfl_sync(lane_mask, nprof[k], lane0);
                if constexpr (ProfilePolicy::strato)
                    stprof = __shfl_sync(lane_mask, nstprof, lane0);
            }
#pragma unroll
            for (int k = 0; k < NCOMP; ++k)
                mprof[k] = __shfl_sync(lane_mask, mprof[k], lane0);
            if constexpr (ProfilePolicy::strato)
                mstprof = __shfl_sync(lane_mask, mstprof, lane0);
            q.knot = {0.f, 0.f, 1.f, 1.f};
            b1 = extinction_at(s.prof, stprof, optics, w);
            bm = extinction_at(mprof, mstprof, optics, w);
        } else
#endif
        {
            q = refr_place(ray, path, x);
            if (curved) {
                float R[9];
                refr_rotation_matrix(ray.axis, q.knot.turn, R);
                d_buf[0] = R[0] * ray.d[0] + R[1] * ray.d[1] + R[2] * ray.d[2];
                d_buf[1] = R[3] * ray.d[0] + R[4] * ray.d[1] + R[5] * ray.d[2];
                d_buf[2] = R[6] * ray.d[0] + R[7] * ray.d[1] + R[8] * ray.d[2];
#pragma unroll
                for (int k = 0; k < 3; ++k) {
                    const float c0 = B0[k], c1 = B0[3 + k], c2 = B0[6 + k];
                    B_buf[k] = R[0] * c0 + R[1] * c1 + R[2] * c2;
                    B_buf[3 + k] = R[3] * c0 + R[4] * c1 + R[5] * c2;
                    B_buf[6 + k] = R[6] * c0 + R[7] * c1 + R[8] * c2;
                }
                dp = d_buf;
                Bp = B_buf;
            }
            if (m.cells) {
                const PathPoint pt = {x, q.h, q.rho, q.z, q.cx, q.sx};
                const PathSegment unused = {};
                const float st = sqrtf(fmaxf(0.f, 1.f - dp[2] * dp[2]));
                point<true>(s, nullptr, dp, Bp, dl, st, unused, 0.f, 0.f, m.h, m.nh, m.chi, m.nc,
                            optics.profile, nullptr, 0, nullptr, 0, true, nullptr, &pt);
            } else {
                s.h = q.h;
                profile_at(q.h, optics.profile, s.prof, stprof);
            }
#ifdef STRATO
            if (m.cells)
                stprof = s.st_prof;
#endif
            b1 = extinction_at(s.prof, stprof, optics, w) * q.knot.stretch;
            bm = refr_beta_eval<false>(ray, path, .5f * (x0 + x), optics, w, true);
        }
        acc += (path.width(x0, x) / 6.f) * ((b0 + b1) + 4.f * bm);
        const float index_ratio = curved ? ray.curve.rows[4] / q.knot.n : 1.f;
        const float att = ((2.f * path.length) * ((path.lower ? gu : 1.f - gu) * m.wu[step])) *
                          (q.knot.stretch * index_ratio * index_ratio) * expf(-((sum.tau - sum.tc) + acc));
        b0 = b1;
        x0 = x;
        float val[4] = {}, logs = 0.f, wg = 0.f, am = 0.f;
        if constexpr (K_FIRST) {
            float bend = 0.f;
            float light = 0.f;
#if FW == 15
            if constexpr (Shared) {
                const float edge = ray.sun.limb_from(sun_lo, sun_vlim, sun_ar);
                if (sun_mu >= edge)
                    light = ray.sun.irradiance_lit(sun_mu, edge, sun_lo, sun_a, sun_ibase, sun_fh, optics, w,
                                                   bend);
            } else
#endif
            {
                light = ray.sun.irradiance(q.h, q.z / (6371.f + q.h), optics, w, bend);
            }
            if (light > 0.f || m.cells) {
                float ground = 0.f, sg = 0.f, mu = 0.f, e[3] = {};
                if (light > 0.f) {
                    const float sb = sinf(bend), half = sinf(.5f * bend);
                    const float ux = q.cx * sb, uy = q.sx * sb, uz = 1.f - 2.f * half * half;
                    mu = clip(dp[0] * ux + dp[1] * uy + dp[2] * uz, -1.f, 1.f);
#pragma unroll
                    for (int k = 0; k < 3; k++)
                        e[k] = Bp[k] * ux + Bp[3 + k] * uy + Bp[6 + k] * uz - dl[k] * mu;
                }
                if (m.cells)
                    for (int c = 0; c < 4; c++) {
                        const int cell = s.cell[c];
                        const float half_weight = .5f * s.sw[c];
                        for (int64_t j = m.goff[cell]; j < m.goff[cell + 1]; ++j) {
                            const float m0 = s.mu * m.gdir[3 * j + 2] + s.exd * m.gdir[3 * j],
                                        m1 = fabsf(s.eyd) * m.gdir[3 * j + 1];
                            const float up = clip(m0 + m1, -1.f, 1.f), down = clip(m0 - m1, -1.f, 1.f);
                            const float weight = half_weight * m.gval[j * FW + w];
                            ground += weight * (refr_phase(up, m.aerosol_g, m.asca, w) +
                                                refr_phase(down, m.aerosol_g, m.asca, w));
                            if constexpr (ProfilePolicy::strato)
                                sg += weight * (mie_phase(up, w, m.st_chi) + mie_phase(down, w, m.st_chi));
                        }
                    }
                float aerosol = s.prof[1] * m.asca[w] *
                                ((light > 0.f ? light * refr_phase(mu, m.aerosol_g, m.asca, w) : 0.f) + ground);
                if constexpr (ProfilePolicy::strato)
                    aerosol += stprof * m.st_sca[w] *
                               ((light > 0.f ? light * mie_phase(mu, w, m.st_chi) : 0.f) + sg);
                const float rayleigh = light * s.prof[0] * m.ext[w];
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    const float direct = .5f * (pu[k] - e[ii[k]] * e[jj[k]]);
                    val[k] = rayleigh * (m.mix * (3.f / (8 * PI)) * direct +
                                         (1.f - m.mix) * (1.f / (8 * PI)) * pu[k]) +
                             aerosol * pu[k] * .5f;
                }
            }
        }
        if (m.cells) {
            // Spherical-harmonic sums of the four corner cells, one order m at a time.
            float sh[4] = {}, sh_st[4] = {};
            if constexpr (!K_FIRST) {
                if (!outside_support(s.h, false)) {
                    const int ir0 = s.ir, ir1 = s.ir + 1;
                    bool live0 = m.skip_thin ? (m.ha[ir0] > 1e-7f * m.hr[ir0]) : (m.ha[ir0] != 0.f);
                    bool live1 = m.skip_thin ? (m.ha[ir1] > 1e-7f * m.hr[ir1]) : (m.ha[ir1] != 0.f);
                    if constexpr (ProfilePolicy::strato) {
                        live0 = live0 || (m.skip_thin ? (m.st_density[ir0] > 1e-7f * m.hr[ir0])
                                                      : (m.st_density[ir0] != 0.f));
                        live1 = live1 || (m.skip_thin ? (m.st_density[ir1] > 1e-7f * m.hr[ir1])
                                                      : (m.st_density[ir1] != 0.f));
                    }
                    if (live0 || live1) {
                        const float zmu = clip(dp[2], -1.f, 1.f);
                        const float st = sqrtf(fmaxf(0.f, 1.f - dp[2] * dp[2]));
                        const float *coefficient[4], *strato[4];
#pragma unroll
                        for (int c = 0; c < 4; c++) {
                            const float *rm = m.src + (int64_t)s.cell[c] * stride * FW + w;
                            coefficient[c] =
                                m.combined ? m.combined + (int64_t)s.cell[c] * K * FW + w : rm + 10 * FW;
                            strato[c] = rm + (10 + K) * FW;
                        }
                        constexpr float inv_sqrt_4pi = 0.28209479177387814f;
                        constexpr float sqrt2 = 1.4142135623730951f;
                        float diag = inv_sqrt_4pi;
                        if (m.combined) {
                            for (int mm = 0; mm <= SH_L; mm++) {
                                if (mm)
                                    diag = (diag * m.dd[mm]) * st;
                                const float cm = s.cm[mm];
                                float z0 = mm ? diag * sqrt2 : diag;
                                int k = mm * (mm + 1) / 2 + mm;
                                float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
                                if (live0) {
                                    p0 += z0 * coefficient[0][(int64_t)k * FW];
                                    p1 += z0 * coefficient[1][(int64_t)k * FW];
                                }
                                if (live1) {
                                    p2 += z0 * coefficient[2][(int64_t)k * FW];
                                    p3 += z0 * coefficient[3][(int64_t)k * FW];
                                }
                                if (mm < SH_L) {
                                    float z1 = (sqrtf(2.f * mm + 3.f) * zmu) * z0;
                                    k += mm + 1;
                                    if (live0) {
                                        p0 += z1 * coefficient[0][(int64_t)k * FW];
                                        p1 += z1 * coefficient[1][(int64_t)k * FW];
                                    }
                                    if (live1) {
                                        p2 += z1 * coefficient[2][(int64_t)k * FW];
                                        p3 += z1 * coefficient[3][(int64_t)k * FW];
                                    }
                                    for (int l = mm + 2; l <= SH_L; ++l) {
                                        k += l;
                                        const float y = (m.aa[k] * zmu) * z1 - m.bb[k] * z0;
                                        z0 = z1;
                                        z1 = y;
                                        if (live0) {
                                            p0 += y * coefficient[0][(int64_t)k * FW];
                                            p1 += y * coefficient[1][(int64_t)k * FW];
                                        }
                                        if (live1) {
                                            p2 += y * coefficient[2][(int64_t)k * FW];
                                            p3 += y * coefficient[3][(int64_t)k * FW];
                                        }
                                    }
                                }
                                sh[0] += cm * p0;
                                sh[1] += cm * p1;
                                sh[2] += cm * p2;
                                sh[3] += cm * p3;
                            }
                        } else {
                            for (int mm = 0; mm <= SH_L; mm++) {
                                if (mm)
                                    diag = (diag * m.dd[mm]) * st;
                                const float cm = s.cm[mm];
                                float z0 = mm ? diag * sqrt2 : diag;
                                float z1 = (sqrtf(2.f * mm + 3.f) * zmu) * z0;
                                float part[4] = {}, part_st[4] = {};
                                int k = mm * (mm + 1) / 2 + mm;
                                for (int l = mm; l <= SH_L; l++) {
                                    float y = z0;
                                    if (l == mm + 1) {
                                        k += mm + 1;
                                        y = z1;
                                    } else if (l > mm + 1) {
                                        k += l;
                                        y = (m.aa[k] * zmu) * z1 - m.bb[k] * z0;
                                        z0 = z1;
                                        z1 = y;
                                    }
                                    if (live0) {
                                        part[0] += y * coefficient[0][(int64_t)k * FW];
                                        part[1] += y * coefficient[1][(int64_t)k * FW];
                                        if constexpr (ProfilePolicy::strato) {
                                            part_st[0] += y * strato[0][(int64_t)k * FW];
                                            part_st[1] += y * strato[1][(int64_t)k * FW];
                                        }
                                    }
                                    if (live1) {
                                        part[2] += y * coefficient[2][(int64_t)k * FW];
                                        part[3] += y * coefficient[3][(int64_t)k * FW];
                                        if constexpr (ProfilePolicy::strato) {
                                            part_st[2] += y * strato[2][(int64_t)k * FW];
                                            part_st[3] += y * strato[3][(int64_t)k * FW];
                                        }
                                    }
                                }
#pragma unroll
                                for (int c = 0; c < 4; c++) {
                                    sh[c] += cm * part[c];
                                    sh_st[c] += cm * part_st[c];
                                }
                            }
                        }
                    }
                }
            }
            for (int c = 0; c < 4; c++) {
                const int cell = s.cell[c], ir = s.ir + c / 2;
                const float *rm = K_FIRST ? m.gm + (int64_t)cell * 4 * FW + w
                                          : m.src + (int64_t)cell * stride * FW + w;
                const float trace = rm[0] + rm[FW] + rm[2 * FW];
                const float density = K_FIRST ? s.prof[0] : support_value(s.h, m.hr[ir], true);
                float aerosol = 0.f;
                if constexpr (!K_FIRST) {
                    aerosol = sh[c] * (m.combined ? 1.f : m.ha[ir]);
                    if constexpr (ProfilePolicy::strato)
                        if (!m.combined)
                            aerosol += sh_st[c] * m.st_density[ir];
                    aerosol = support_value(s.h, aerosol, false);
                }
                float tr = 0.f;
                for (int k = 0; k < 4; k++) {
                    float rotated = 0.f;
                    for (int j = 0; j < 4; j++)
                        rotated += s.T[4 * k + j] * rm[j * FW];
                    const float tensor = density * (m.mix * rotated + (1.f - m.mix) / 3.f * trace * pu[k]) +
                                         aerosol * .5f * pu[k];
                    val[k] += s.sw[c] * tensor;
                    if (k < 3)
                        tr += tensor;
                }
                if (!K_FIRST && tr >= TRACE_MIN) {
                    logs += s.sw[c] * logf(tr);
                    wg += s.sw[c];
                    am += s.sw[c] * tr;
                }
            }
        }
        const float scale =
            (!K_FIRST && wg > 0.f && am >= TRACE_MIN) ? expf(logs - wg * logf(am / wg)) : 1.f;
        for (int k = 0; k < 4; k++)
            kah(sum.total[k], sum.error[k], (val[k] * scale) * att);
    }
    const float x1 = path.end();
    const float b1_end = refr_beta_eval<Shared>(ray, path, x1, optics, w, true);
    const float bm_end = refr_beta_eval<Shared>(ray, path, .5f * (x0 + x1), optics, w, true);
    acc += (path.width(x0, x1) / 6.f) * ((b0 + b1_end) + 4.f * bm_end);
    kah(sum.tau, sum.tc, acc);
}

// mode bit 0: curved view paths (ray_class, ray_axis and knots are read).
// mode bit 1: direct beam only; the ground-reflected terms come from the straight transport.
// mode bit 2: combined SH plane zeroes rows with aerosol/strato density <= 1e-7 * hr.
extern "C" __global__ void
refracted_rays(long long ray_lo, int nr, int mode, const int64_t *cell_off, int ncell, const float *starts,
               const float *targets, const float *dirs, const RayGeometry *ray_geometry,
               const uint32_t *edge_off, const PathEdge *edges, const uint16_t *lower,
               const int *ray_class, const float *ray_axis, const float *knots, const int *knot_count,
               const int *knot_row, int class_lo, int nclass, int knot_stride, int nq,
               const float *u, const float *wu, int nh, int nc, const float *h, const float *chi,
               const float *hr, const float *ha, const float *aa, const float *bb, const float *dd,
               const float *ext, const float *asca, const float *gm, const int64_t *goff, const float *gdir,
               const float *gval, float aerosol_g, float mix, float height, const float *profile_table,
               int mask, float air_surface, const float *aer2, const float *st_ext, const float *st_sca,
               const float *st_chi, const float *st_density, float st_center, float st_sigma, float st_norm,
               const int *lane_table, const float *beam_h, const float *beam_root, const float *shift,
               const float *fields, int nbh, int nbx, int beam_bias, float beam_inverse_step,
               const float *sun_h, const float *sun_col, const float *sun_st, int nsh, int nsx,
               const float *src, const float *combined, float *out, int *crossings) {
    const long long thread = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const int w = (int)(thread % REFR_LANES);
    const long long local = thread / REFR_LANES;
    if (local >= nr || w >= FW)
        return;
    const long long index = ray_lo + local;
    int cell = 0, above = ncell;
    while (above - cell > 1) {
        const int middle = (cell + above) / 2;
        if (cell_off[middle] <= index)
            cell = middle;
        else
            above = middle;
    }
    const float *p = starts + 5 * (int64_t)cell, *B = targets + 9 * (int64_t)cell;
    const int table = lane_table[w];
    const bool curved = (mode & 1) != 0;
    RefrRay ray;
    ray.p = p;
    ray.d = dirs + 3 * index;
    ray.axis[0] = ray.axis[1] = ray.axis[2] = 0.f;
    ray.curve = {nullptr, 0, 0};
    // Only first-order light reads the field table; a source pass gets no table.
    const float *table_fields = nullptr;
    if constexpr (K_FIRST)
        table_fields = fields + (int64_t)table * nbh * nbx * 8;
    ray.sun = {beam_h, beam_root, shift + (int64_t)table * nbh, table_fields,
               nbh, nbx, beam_bias, beam_inverse_step, sun_h, sun_col, sun_st, nsh, nsx};
    if (curved) {
        const int k = ray_class[index] - class_lo;
        if (k < 0 || k >= nclass)
            return;
        for (int i = 0; i < 3; ++i)
            ray.axis[i] = ray_axis[3 * index + i];
        ray.curve = {knots + ((int64_t)table * nclass + k) * knot_stride * 5, knot_count[class_lo + k],
                     knot_row[class_lo + k]};
    }
    const ProfileParams prof = {height, aer2, profile_table, mask, air_surface, st_center, st_sigma, st_norm};
    const ExtinctionParams optics = {prof, ext, st_ext};
    const RefrMedium medium = {nq, u, wu, nh, nc, h, chi, hr, ha, aa, bb, dd, ext, asca, gm, goff, gdir, gval,
                               aerosol_g, mix, st_sca, st_chi, st_density, src, combined, !(mode & 2),
                               ((mode & 4) != 0) && (combined != nullptr)};
    float dl[3];
    for (int j = 0; j < 3; ++j)
        dl[j] = B[j] * ray.d[0] + B[3 + j] * ray.d[1] + B[6 + j] * ray.d[2];
    const float pu[4] = {1.f - dl[0] * dl[0], 1.f - dl[1] * dl[1], 1.f - dl[2] * dl[2], -dl[0] * dl[2]};
    RefrSum sum = {};
    int found = 0;
    const int64_t first = edge_off[index], last = (int64_t)edge_off[index + 1] - 1;
#if FW == 15
    const unsigned lane_mask = refr_lane_mask();
    const int lane0 = refr_lane0();
#endif
    for (int64_t seg = first; seg < last; ++seg) {
        const PathSegment path =
            path_segment(p, ray_geometry[index], edges + seg, (lower[index] >> (seg - first)) & 1);
        if (!(path.length > 0.f))
            continue;
        float xa = path.start();
        if constexpr (K_FIRST) {
            const float x_end = path.end();
#if FW == 15
            if (!curved) {
                int lo_min = 0, lo_max = 0, outside_shadow = 0;
                float vlim_hi = 0.f, ar_hi = 0.f, vlim_lo = 0.f, ar_lo = 0.f;
                float mu_lo = 0.f, mu_hi = 0.f;
                if (w == 0) {
                    const float t_a = path.distance(xa), t_b = path.distance(x_end);
                    const float h_a = refr_height(path, t_a), h_b = refr_height(path, t_b);
                    float h_min = fminf(h_a, h_b), h_max = fmaxf(h_a, h_b);
                    if (t_a < -path.ray.pd && -path.ray.pd < t_b)
                        h_min = fminf(h_min, refr_height(path, -path.ray.pd));
                    ray.sun.limb_geom(h_min, lo_min, vlim_hi, ar_hi);
                    ray.sun.limb_geom(h_max, lo_max, vlim_lo, ar_lo);
                    const float z_a = fmaf(t_a, ray.d[2], ray.p[2]), z_b = fmaf(t_b, ray.d[2], ray.p[2]);
                    const float z_min = fminf(z_a, z_b), z_max = fmaxf(z_a, z_b);
                    const float r_min = 6371.f + h_min, r_max = 6371.f + h_max;
                    mu_lo = z_min / (z_min >= 0.f ? r_max : r_min);
                    mu_hi = z_max / (z_max >= 0.f ? r_min : r_max);
                    outside_shadow = (path.ray.shadow_begin >= path.ray.shadow_end ||
                                      t_b <= path.ray.shadow_begin || t_a >= path.ray.shadow_end)
                                         ? 1
                                         : 0;
                }
                lo_min = __shfl_sync(lane_mask, lo_min, lane0);
                lo_max = __shfl_sync(lane_mask, lo_max, lane0);
                vlim_hi = __shfl_sync(lane_mask, vlim_hi, lane0);
                ar_hi = __shfl_sync(lane_mask, ar_hi, lane0);
                vlim_lo = __shfl_sync(lane_mask, vlim_lo, lane0);
                ar_lo = __shfl_sync(lane_mask, ar_lo, lane0);
                mu_lo = __shfl_sync(lane_mask, mu_lo, lane0);
                mu_hi = __shfl_sync(lane_mask, mu_hi, lane0);
                outside_shadow = __shfl_sync(lane_mask, outside_shadow, lane0);
                const float limb_hi = ray.sun.limb_from(lo_min, vlim_hi, ar_hi);
                const float limb_lo = ray.sun.limb_from(lo_max, vlim_lo, ar_lo);
                bool need_probe = true;
                bool seg_dark = false;
                if (outside_shadow && ray.sun.shift[0] <= -1e-3f && ray.sun.shift[ray.sun.nh - 1] <= -1e-3f) {
                    need_probe = false;
                } else if (mu_lo > limb_hi + 1e-4f) {
                    need_probe = false;
                } else if (mu_hi < limb_lo - 1e-4f) {
                    need_probe = false;
                    seg_dark = true;
                }
                if (__ballot_sync(lane_mask, need_probe) == 0u) {
                    const bool all_dark = (__ballot_sync(lane_mask, seg_dark) == lane_mask);
                    if (all_dark && !medium.cells) {
                        if (seg + 1 < last)
                            refr_dark_tau<true>(sum, ray, path, medium, optics, w);
                    } else {
                        refr_segment<true>(sum, ray, path, xa, x_end, B, dl, pu, medium, optics, w);
                    }
                    continue;
                }
                // Split where the direct beam crosses the refracted limb of this wavelength. Probes at
                // sixteenths share the wavelength-independent straight-ray geometry from lane 0.
                bool any_split = false;
                float before = xa;
                int p_lo = 0;
                float p_vlim = 0.f, p_ar = 0.f, p_mu = 0.f;
                if (w == 0) {
                    const float t0 = path.distance(xa);
                    const float h0 = refr_height(path, t0);
                    ray.sun.limb_geom(h0, p_lo, p_vlim, p_ar);
                    p_mu = fmaf(t0, ray.d[2], ray.p[2]) / (6371.f + h0);
                }
                p_lo = __shfl_sync(lane_mask, p_lo, lane0);
                p_vlim = __shfl_sync(lane_mask, p_vlim, lane0);
                p_ar = __shfl_sync(lane_mask, p_ar, lane0);
                p_mu = __shfl_sync(lane_mask, p_mu, lane0);
                float g_before = p_mu - ray.sun.limb_from(p_lo, p_vlim, p_ar);
                bool bright = g_before >= 0.f;
                for (int i = 1; i <= REFR_PROBES; ++i) {
                    const float x = i == REFR_PROBES ? x_end : path.start() + (float)i / REFR_PROBES;
                    if (w == 0) {
                        const float ti = path.distance(x);
                        const float hi = refr_height(path, ti);
                        ray.sun.limb_geom(hi, p_lo, p_vlim, p_ar);
                        p_mu = fmaf(ti, ray.d[2], ray.p[2]) / (6371.f + hi);
                    }
                    p_lo = __shfl_sync(lane_mask, p_lo, lane0);
                    p_vlim = __shfl_sync(lane_mask, p_vlim, lane0);
                    p_ar = __shfl_sync(lane_mask, p_ar, lane0);
                    p_mu = __shfl_sync(lane_mask, p_mu, lane0);
                    const float g_x = p_mu - ray.sun.limb_from(p_lo, p_vlim, p_ar);
                    const bool lit = g_x >= 0.f;
                    if (lit != bright) {
                        const float root = refr_find_root(ray, path, before, x, g_before, g_x, bright);
                        refr_segment<false>(sum, ray, path, xa, root, B, dl, pu, medium, optics, w);
                        xa = fmaxf(xa, root);
                        bright = lit;
                        any_split = true;
                        ++found;
                    }
                    before = x;
                    g_before = g_x;
                }
                if (__ballot_sync(lane_mask, any_split) == 0u)
                    refr_segment<true>(sum, ray, path, xa, x_end, B, dl, pu, medium, optics, w);
                else
                    refr_segment<false>(sum, ray, path, xa, x_end, B, dl, pu, medium, optics, w);
                continue;
            }
#endif
            const float t_a = path.distance(xa), t_b = path.distance(x_end);
            const float h_a = refr_height(path, t_a), h_b = refr_height(path, t_b);
            float h_min = fminf(h_a, h_b), h_max = fmaxf(h_a, h_b);
            if (t_a < -path.ray.pd && -path.ray.pd < t_b)
                h_min = fminf(h_min, refr_height(path, -path.ray.pd));
            int lo_min, lo_max;
            float vlim_hi, ar_hi, vlim_lo, ar_lo;
            ray.sun.limb_geom(h_min, lo_min, vlim_hi, ar_hi);
            ray.sun.limb_geom(h_max, lo_max, vlim_lo, ar_lo);
            const float limb_hi = ray.sun.limb_from(lo_min, vlim_hi, ar_hi);
            const float limb_lo = ray.sun.limb_from(lo_max, vlim_lo, ar_lo);
            const float z_a = fmaf(t_a, ray.d[2], ray.p[2]), z_b = fmaf(t_b, ray.d[2], ray.p[2]);
            const float r_min = 6371.f + h_min, r_max = 6371.f + h_max;
            float z_err = 0.f;
            if (curved) {
                const int row_a =
                    h_a == h_min ? lo_min
                                 : (h_a == h_max ? lo_max
                                                 : ray.sun.row(fminf(h_a, ray.sun.height[ray.sun.nh - 1])));
                const int row_b =
                    h_b == h_min ? lo_min
                                 : (h_b == h_max ? lo_max
                                                 : ray.sun.row(fminf(h_b, ray.sun.height[ray.sun.nh - 1])));
                const float arc_a = ray.curve.at_field(t_a, row_a, 1, 0.f);
                const float arc_b = ray.curve.at_field(t_b, row_b, 1, 0.f);
                z_err = fmaxf(fabsf(arc_a), fabsf(arc_b)) * r_max;
            }
            const float z_min = fminf(z_a, z_b) - z_err, z_max = fmaxf(z_a, z_b) + z_err;
            const float mu_lo = z_min / (z_min >= 0.f ? r_max : r_min);
            const float mu_hi = z_max / (z_max >= 0.f ? r_min : r_max);
            const bool outside_shadow =
                !curved && (path.ray.shadow_begin >= path.ray.shadow_end ||
                            t_b <= path.ray.shadow_begin || t_a >= path.ray.shadow_end);
            bool need_probe = true;
            bool seg_dark = false;
            if (outside_shadow && ray.sun.shift[0] <= -1e-3f && ray.sun.shift[ray.sun.nh - 1] <= -1e-3f) {
                need_probe = false;
            } else if (mu_lo > limb_hi + 1e-4f) {
                need_probe = false;
            } else if (mu_hi < limb_lo - 1e-4f) {
                need_probe = false;
                seg_dark = true;
            }
            if (!need_probe && seg_dark && !medium.cells) {
                if (seg + 1 < last)
                    refr_dark_tau<false>(sum, ray, path, medium, optics, w);
                continue;
            }
            if (need_probe) {
                // Split where the direct beam crosses the refracted limb of this wavelength. Probes at
                // sixteenths also find an interval with two crossings of opposite sense.
                float before = xa;
                float g_before = refr_gap(ray, path, xa);
                bool bright = g_before >= 0.f;
                for (int i = 1; i <= REFR_PROBES; ++i) {
                    const float x = i == REFR_PROBES ? x_end : path.start() + (float)i / REFR_PROBES;
                    const float g_x = refr_gap(ray, path, x);
                    const bool lit = g_x >= 0.f;
                    if (lit != bright) {
                        const float root = refr_find_root(ray, path, before, x, g_before, g_x, bright);
                        refr_segment<false>(sum, ray, path, xa, root, B, dl, pu, medium, optics, w);
                        xa = fmaxf(xa, root);
                        bright = lit;
                        ++found;
                    }
                    before = x;
                    g_before = g_x;
                }
            }
        }
        refr_segment<false>(sum, ray, path, xa, path.end(), B, dl, pu, medium, optics, w);
    }
    for (int k = 0; k < 4; k++)
        out[(local * FW + w) * 4 + k] = sum.total[k];
    if (crossings)
        crossings[local * FW + w] = found;
}
