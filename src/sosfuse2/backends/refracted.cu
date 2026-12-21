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

// Shared traversal is restricted to straight, unsplit 15-wavelength intervals.
// Each half-warp owns a different ray. Lane 15 of each group returns at entry.
// A vote or broadcast always involves exactly the other 15 lanes of that group.
__device__ __forceinline__ int refr_lane0() {
    return (threadIdx.x & 31) & ~15;
}
__device__ __forceinline__ unsigned refr_lane_mask() {
    return 0x7fffu << refr_lane0();
}
template <class T>
__device__ __forceinline__ T refr_share(T value) {
    return __shfl_sync(refr_lane_mask(), value, refr_lane0());
}

struct RefrLimb {
    int row;
    float vacuum, fraction;

    __device__ __forceinline__ void broadcast() {
        row = refr_share(row);
        vacuum = refr_share(vacuum);
        fraction = refr_share(fraction);
    }
};

struct RefrBeamPoint {
    RefrLimb limb;
    float mu, fraction;
    int base;
    float base_fraction;

    __device__ __forceinline__ void broadcast() {
        limb.broadcast();
        mu = refr_share(mu);
        fraction = refr_share(fraction);
        base = refr_share(base);
        base_fraction = refr_share(base_fraction);
    }
};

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
    __device__ __forceinline__ RefrLimb limb_geometry(float h) const {
        const int lo = row(fminf(h, height[nh - 1]));
        const float ar = (sqrtf(h) - root_height[lo]) / (root_height[lo + 1] - root_height[lo]);
        return {lo, -sqrtf(h * (12742.f + h)) / (6371.f + h), ar};
    }

    __device__ __forceinline__ float limb(const RefrLimb &p) const {
        return p.vacuum + shift[p.row] + p.fraction * (shift[p.row + 1] - shift[p.row]);
    }

    // The refracted and straight solar tables use different height axes.
    __device__ __forceinline__ RefrBeamPoint coordinates(float h, float z) const {
        const float mu = z / (6371.f + h);
        h = fminf(fmaxf(0.f, h), height[nh - 1]);
        const RefrLimb edge = limb_geometry(h);
        const int lo = edge.row;
        const float a = (h - height[lo]) / (height[lo + 1] - height[lo]);
        const int base_row = search(base_h, bh, h);
        const float fh = (h - base_h[base_row]) / (base_h[base_row + 1] - base_h[base_row]);
        return {edge, mu, a, base_row, fh};
    }

    __device__ __forceinline__ float irradiance(const RefrBeamPoint &point, const ExtinctionParams &optics,
                                               int wave, float &bend) const {
        const float mu = point.mu, edge = limb(point.limb);
        if (mu < edge)
            return 0.f;
        const int lo = point.limb.row, i_base = point.base;
        const float a = point.fraction, fh = point.base_fraction;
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
    RefrKnot knot;
};
// Height at distance t along the straight equal-height ray from the difference of squared radii,
// which stays exact where the radius itself has no digits left for the altitude.
__device__ __forceinline__ float refr_height(const PathSegment &path, float t) {
    const float diff = t * (2.f * path.ray.pd + t);
    const float r = sqrtf(fmaf(path.r0, path.r0, diff));
    return clip(path.h0 + diff / (r + path.r0), 0.f, TOP_KM);
}

// Position at signed fraction x. A view curve preserves the height of the
// straight ray, moving the node along the sphere and turning its local frame.
template <bool Shared>
__device__ __forceinline__ RefrPlace refr_place(const RefrRay &ray, const PathSegment &path, float x) {
    RefrPlace q;
    q.t = path.distance(x);
    q.h = refr_height(path, q.t);
    q.knot = {0.f, 0.f, 1.f, 1.f};
    float v[3] = {fmaf(q.t, ray.d[0], ray.p[0]), fmaf(q.t, ray.d[1], ray.p[1]),
                  fmaf(q.t, ray.d[2], ray.p[2])};
    if (!Shared && ray.curve.count) {
        const int row = ray.sun.row(fminf(q.h, ray.sun.height[ray.sun.nh - 1]));
        q.knot = ray.curve.at(q.t, row);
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

__device__ __forceinline__ void refr_turn(const RefrRay &ray, float turn, const float *B0, float *d,
                                           float *B) {
    float R[9];
    refr_rotation_matrix(ray.axis, turn, R);
    d[0] = R[0] * ray.d[0] + R[1] * ray.d[1] + R[2] * ray.d[2];
    d[1] = R[3] * ray.d[0] + R[4] * ray.d[1] + R[5] * ray.d[2];
    d[2] = R[6] * ray.d[0] + R[7] * ray.d[1] + R[8] * ray.d[2];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const float c0 = B0[k], c1 = B0[3 + k], c2 = B0[6 + k];
        B[k] = R[0] * c0 + R[1] * c1 + R[2] * c2;
        B[3 + k] = R[3] * c0 + R[4] * c1 + R[5] * c2;
        B[6 + k] = R[6] * c0 + R[7] * c1 + R[8] * c2;
    }
}

// Solar cosine minus limb cosine. Roots inside a split are always solved
// privately, even if the coarse probes used the same geometry in all lanes.
template <bool Shared = false>
__device__ __forceinline__ float refr_gap(const RefrRay &ray, const PathSegment &path, float x, int w = 0) {
    RefrLimb edge = {};
    float mu = 0.f;
    if (!Shared || w == 0) {
        const float t = path.distance(x);
        const float h = refr_height(path, t);
        edge = ray.sun.limb_geometry(h);
        float z = fmaf(t, ray.d[2], ray.p[2]);
        if (!Shared && ray.curve.count) {
            const float v[3] = {fmaf(t, ray.d[0], ray.p[0]), fmaf(t, ray.d[1], ray.p[1]), z};
            z = refr_rotate_z(ray.axis, ray.curve.at_field(t, edge.row, 1, 0.f), v);
        }
        mu = z / (6371.f + h);
    }
    if constexpr (Shared) {
        edge.broadcast();
        mu = refr_share(mu);
    }
    return mu - ray.sun.limb(edge);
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
    if constexpr (Shared) {
        float prof[NCOMP] = {}, stprof = 0.f;
        if (w == 0) {
            const float h = support ? path.height(x) : refr_height(path, path.distance(x));
            profile_at(h, optics.profile, prof, stprof);
        }
#pragma unroll
        for (int k = 0; k < NCOMP; ++k)
            prof[k] = refr_share(prof[k]);
        if constexpr (ProfilePolicy::strato)
            stprof = refr_share(stprof);
        return extinction_at(prof, stprof, optics, w);
    }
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

// Reuse the straight grid stencil, frame and profile. The refracted beam
// obtains solar columns from its own tables, never from the straight path.
__device__ __noinline__ void refr_point(PointData &s, const RefrPlace &q, float x,
                                         const float *d, const float *B, const float *dl,
                                         const float *h, int nh, const float *chi, int nc,
                                         const ProfileParams &profile) {
    const PathPoint pt = {x, q.h, q.rho, q.z, q.cx, q.sx};
    s.h = pt.h;
    float dot[3] = {};
    point_frame(s, dot, pt, d, B, dl, h, nh, chi, nc);
    if constexpr (K_FIRST) {
        s.mu = dot[2];
        s.exd = dot[0];
        s.eyd = dot[1];
    } else {
        const float st = sqrtf(fmaxf(0.f, 1.f - d[2] * d[2]));
        point_azimuth(s, pt, d, st);
    }
    point_profile(s, profile);
}

// ---- Scattering at a quadrature node ----

__device__ __forceinline__ void refr_ground(const RefrMedium &m, const PointData &s, int w,
                                             float &ground, float &sg) {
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
}

// Project the bent solar direction into the outgoing polarization frame.
// Ground light still contributes when the direct beam is below the limb.
__device__ __forceinline__ void refr_direct(const RefrMedium &m, const RefrPlace &q, const PointData &s,
                                             const float *dp, const float *Bp, const float *dl, const float *pu,
                                             float light, float bend, float stprof, int w, float *val) {
    if (!(light > 0.f || m.cells))
        return;
    const int ii[4] = {0, 1, 2, 0}, jj[4] = {0, 1, 2, 2};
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
        refr_ground(m, s, w, ground, sg);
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

constexpr int refr_stride = ProfilePolicy::strato ? SRC_ROWS_ST : SRC_ROWS;

__device__ __forceinline__ bool refr_live(const RefrMedium &m, int ir) {
    const float threshold = 1e-7f * m.hr[ir];
    bool active = m.skip_thin ? m.ha[ir] > threshold : m.ha[ir] != 0.f;
    if constexpr (ProfilePolicy::strato)
        active = active || (m.skip_thin ? m.st_density[ir] > threshold : m.st_density[ir] != 0.f);
    return active;
}

// The four interpolation corners form two pairs at consecutive heights.
// The combined plane already includes both species and their densities.
// Both layouts evaluate the same associated Legendre recurrence, in degree
// order within each azimuthal order. Keep the two partial sums independent.
struct RefrHarmonics {
    float tropo[4], strato[4];

    template <bool Combined>
    __device__ __forceinline__ void add(const float *const *row, bool low, bool high, int k, float y) {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c < 2 ? low : high) {
                tropo[c] += y * row[c][(int64_t)k * FW];
                if constexpr (!Combined && ProfilePolicy::strato)
                    strato[c] += y * row[c][(int64_t)(K + k) * FW];
            }
        }
    }

    template <bool Combined>
    __device__ __forceinline__ void contract(const RefrMedium &m, const PointData &s, float dz, int w) {
        const bool low = refr_live(m, s.ir), high = refr_live(m, s.ir + 1);
        if (!low && !high)
            return;
        const float *row[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int64_t cell = s.cell[c];
            if constexpr (Combined)
                row[c] = m.combined + cell * K * FW + w;
            else
                row[c] = m.src + (cell * refr_stride + 10) * FW + w;
        }

        const float zmu = clip(dz, -1.f, 1.f);
        const float st = sqrtf(fmaxf(0.f, 1.f - dz * dz));
        constexpr float inv_sqrt_4pi = 0.28209479177387814f;
        constexpr float sqrt2 = 1.4142135623730951f;
        float diag = inv_sqrt_4pi;
        for (int mm = 0; mm <= SH_L; ++mm) {
            if (mm)
                diag = (diag * m.dd[mm]) * st;
            const float cm = s.cm[mm];
            float z0 = mm ? diag * sqrt2 : diag;
            int k = mm * (mm + 1) / 2 + mm;
            RefrHarmonics part = {};
            part.add<Combined>(row, low, high, k, z0);
            if (mm < SH_L) {
                float z1 = (sqrtf(2.f * mm + 3.f) * zmu) * z0;
                k += mm + 1;
                part.add<Combined>(row, low, high, k, z1);
                for (int l = mm + 2; l <= SH_L; ++l) {
                    k += l;
                    const float y = (m.aa[k] * zmu) * z1 - m.bb[k] * z0;
                    z0 = z1;
                    z1 = y;
                    part.add<Combined>(row, low, high, k, y);
                }
            }
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                tropo[c] += cm * part.tropo[c];
                if constexpr (!Combined && ProfilePolicy::strato)
                    strato[c] += cm * part.strato[c];
            }
        }
    }
};

// Add the corner tensors and return the geometric-to-arithmetic trace correction.
__device__ __forceinline__ float refr_corners(const RefrMedium &m, const PointData &s, float dz,
                                               const float *pu, int w, float *val) {
    RefrHarmonics sh = {};
    if constexpr (!K_FIRST) {
        if (!outside_support(s.h, false)) {
            if (m.combined)
                sh.contract<true>(m, s, dz, w);
            else
                sh.contract<false>(m, s, dz, w);
        }
    }
    float logs = 0.f, wg = 0.f, am = 0.f;
    for (int c = 0; c < 4; c++) {
        const int cell = s.cell[c], ir = s.ir + c / 2;
        const float *rm = K_FIRST ? m.gm + (int64_t)cell * 4 * FW + w
                                  : m.src + (int64_t)cell * refr_stride * FW + w;
        const float trace = rm[0] + rm[FW] + rm[2 * FW];
        const float density = K_FIRST ? s.prof[0] : support_value(s.h, m.hr[ir], true);
        float aerosol = 0.f;
        if constexpr (!K_FIRST) {
            aerosol = sh.tropo[c] * (m.combined ? 1.f : m.ha[ir]);
            if constexpr (ProfilePolicy::strato)
                if (!m.combined)
                    aerosol += sh.strato[c] * m.st_density[ir];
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
    return (!K_FIRST && wg > 0.f && am >= TRACE_MIN) ? expf(logs - wg * logf(am / wg)) : 1.f;
}

// ---- Optical depth and radiance integration ----

// The last Simpson panel advances optical depth to the end of the interval
// even though there is no quadrature weight there. Only the interval sum
// crosses into the compensated accumulator.
struct RefrDepth {
    float x, beta, depth;

    __device__ __forceinline__ void advance(const PathSegment &path, float next, float b1, float bm) {
        depth += (path.width(x, next) / 6.f) * ((beta + b1) + 4.f * bm);
        x = next;
        beta = b1;
    }

    template <bool Shared>
    __device__ __forceinline__ void finish(RefrSum &sum, const RefrRay &ray, const PathSegment &path,
                                            const ExtinctionParams &optics, int w) {
        const float end = path.end();
        const float b1 = refr_beta_eval<Shared>(ray, path, end, optics, w, true);
        const float bm = refr_beta_eval<Shared>(ray, path, .5f * (x + end), optics, w, true);
        advance(path, end, b1, bm);
        kah(sum.tau, sum.tc, depth);
    }
};

// Simpson optical depth on a direct-only segment proven dark everywhere (no scattering contribution).
template <bool Shared>
__device__ __noinline__ void refr_dark_tau(RefrSum &sum, const RefrRay &ray, const PathSegment &path,
                                           const RefrMedium &m, const ExtinctionParams &optics, int w) {
    RefrDepth prefix = {path.start(), refr_beta_eval<Shared>(ray, path, path.start(), optics, w, true), 0.f};
    for (int step = 0; step < m.nq; ++step) {
        const float x = path.node(m.u[step]);
        const float b1 = refr_beta_eval<Shared>(ray, path, x, optics, w, false);
        const float bm = refr_beta_eval<Shared>(ray, path, .5f * (prefix.x + x), optics, w, true);
        prefix.advance(path, x, b1, bm);
    }
    prefix.finish<Shared>(sum, ray, path, optics, w);
}

// In a shared interval, compute one location per spectral group. A direct-only
// interval needs rho and z only on the leader, for the solar table lookup.
template <bool Shared>
__device__ __forceinline__ RefrPlace
refr_node(const RefrRay &ray, const PathSegment &path, float x, bool cells, int w) {
    RefrPlace q = {};
    if (!Shared || w == 0) {
        q = refr_place<Shared>(ray, path, x);
    }
    if constexpr (Shared) {
        q.h = refr_share(q.h);
        q.cx = refr_share(q.cx);
        q.sx = refr_share(q.sx);
        if (cells) {
            q.rho = refr_share(q.rho);
            q.z = refr_share(q.z);
        }
        q.knot = {0.f, 0.f, 1.f, 1.f};
    }
    return q;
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
    const bool curved = !Shared && ray.curve.count > 0;
    RefrDepth prefix = {path.start(), refr_beta_eval<Shared>(ray, path, path.start(), optics, w, true), 0.f};
    for (int step = 0; step < m.nq; ++step) {
        const float gu = m.u[step], x = path.node(gu);
        const RefrPlace q = refr_node<Shared>(ray, path, x, m.cells, w);
        float d_buf[3], B_buf[9];
        const float *dp = ray.d, *Bp = B0;
        if (curved) {
            refr_turn(ray, q.knot.turn, B0, d_buf, B_buf);
            dp = d_buf;
            Bp = B_buf;
        }

        PointData s;
        float stprof = 0.f;
        if (m.cells) {
            refr_point(s, q, x, dp, Bp, dl, m.h, m.nh, m.chi, m.nc, optics.profile);
#ifdef STRATO
            stprof = s.st_prof;
#endif
        } else if constexpr (Shared) {
            float prof[NCOMP] = {};
            if (w == 0)
                profile_at(q.h, optics.profile, prof, stprof);
#pragma unroll
            for (int k = 0; k < NCOMP; ++k)
                s.prof[k] = refr_share(prof[k]);
            if constexpr (ProfilePolicy::strato)
                stprof = refr_share(stprof);
        } else {
            profile_at(q.h, optics.profile, s.prof, stprof);
        }
        const float b1 = extinction_at(s.prof, stprof, optics, w) * q.knot.stretch;
        const float bm = refr_beta_eval<Shared>(ray, path, .5f * (prefix.x + x), optics, w, true);
        prefix.advance(path, x, b1, bm);
        const float index_ratio = curved ? ray.curve.rows[4] / q.knot.n : 1.f;
        const float att = ((2.f * path.length) * ((path.lower ? gu : 1.f - gu) * m.wu[step])) *
                          (q.knot.stretch * index_ratio * index_ratio) * expf(-((sum.tau - sum.tc) + prefix.depth));

        float val[4] = {};
        if constexpr (K_FIRST) {
            RefrBeamPoint beam = {};
            if (!Shared || w == 0)
                beam = ray.sun.coordinates(q.h, q.z);
            if constexpr (Shared)
                beam.broadcast();
            float bend = 0.f;
            const float light = ray.sun.irradiance(beam, optics, w, bend);
            refr_direct(m, q, s, dp, Bp, dl, pu, light, bend, stprof, w, val);
        }
        const float scale = m.cells ? refr_corners(m, s, dp[2], pu, w, val) : 1.f;
        for (int k = 0; k < 4; k++)
            kah(sum.total[k], sum.error[k], (val[k] * scale) * att);
    }
    prefix.finish<Shared>(sum, ray, path, optics, w);
}

// ---- Solar limb crossings ----

// Bounds cover the entire segment, including a tangent in its interior.
// Only geometry is shared. A given wavelength has its own limb shift.
struct RefrBounds {
    RefrLimb at_min, at_max;
    float mu_lo, mu_hi;
    int outside_shadow;

    __device__ __forceinline__ void broadcast() {
        at_min.broadcast();
        at_max.broadcast();
        mu_lo = refr_share(mu_lo);
        mu_hi = refr_share(mu_hi);
        outside_shadow = refr_share(outside_shadow);
    }

    __device__ __forceinline__ void locate(const RefrRay &ray, const PathSegment &path, bool curved) {
        const float t_a = path.distance(path.start()), t_b = path.distance(path.end());
        const float h_a = refr_height(path, t_a), h_b = refr_height(path, t_b);
        float h_min = fminf(h_a, h_b), h_max = fmaxf(h_a, h_b);
        if (t_a < -path.ray.pd && -path.ray.pd < t_b)
            h_min = fminf(h_min, refr_height(path, -path.ray.pd));
        at_min = ray.sun.limb_geometry(h_min);
        at_max = ray.sun.limb_geometry(h_max);
        const float z_a = fmaf(t_a, ray.d[2], ray.p[2]), z_b = fmaf(t_b, ray.d[2], ray.p[2]);
        const float r_min = 6371.f + h_min, r_max = 6371.f + h_max;
        float z_err = 0.f;
        if (curved) {
            // Rotating an endpoint by arc changes z by at most radius * |arc|.
            const auto row = [&](float h) {
                if (h == h_min)
                    return at_min.row;
                if (h == h_max)
                    return at_max.row;
                return ray.sun.row(fminf(h, ray.sun.height[ray.sun.nh - 1]));
            };
            const float arc_a = ray.curve.at_field(t_a, row(h_a), 1, 0.f);
            const float arc_b = ray.curve.at_field(t_b, row(h_b), 1, 0.f);
            z_err = fmaxf(fabsf(arc_a), fabsf(arc_b)) * r_max;
        }
        const float z_min = fminf(z_a, z_b) - z_err, z_max = fmaxf(z_a, z_b) + z_err;
        mu_lo = z_min / (z_min >= 0.f ? r_max : r_min);
        mu_hi = z_max / (z_max >= 0.f ? r_min : r_max);
        outside_shadow =
            !curved && (path.ray.shadow_begin >= path.ray.shadow_end ||
                        t_b <= path.ray.shadow_begin || t_a >= path.ray.shadow_end);
    }
};

enum class RefrLight { lit, dark, probe };

template <bool Shared>
__device__ __forceinline__ RefrLight refr_light(const RefrRay &ray, const PathSegment &path, bool curved,
                                                int w) {
    RefrBounds span = {};
    if (!Shared || w == 0)
        span.locate(ray, path, curved);
    if constexpr (Shared)
        span.broadcast();

    const RefrSun &sun = ray.sun;
    if (span.outside_shadow && sun.shift[0] <= -1e-3f && sun.shift[sun.nh - 1] <= -1e-3f)
        return RefrLight::lit;
    if (span.mu_lo > sun.limb(span.at_min) + 1e-4f)
        return RefrLight::lit;
    if (span.mu_hi < sun.limb(span.at_max) - 1e-4f)
        return RefrLight::dark;
    return RefrLight::probe;
}

// One probe interval may contain a crossing in either direction. Every lane
// visits all probes if any lane needs them. A split is private to its lane,
// so the final interval can be shared only when the whole group stayed intact.
template <bool Shared>
__device__ __forceinline__ int
refr_first_segment(RefrSum &sum, const RefrRay &ray, const PathSegment &path, const float *B,
                   const float *dl, const float *pu, const RefrMedium &m, const ExtinctionParams &optics,
                   bool curved, bool last, int w) {
    const RefrLight light = refr_light<Shared>(ray, path, curved, w);
    bool probe = light == RefrLight::probe, dark = light == RefrLight::dark;
    if constexpr (Shared) {
        probe = __ballot_sync(refr_lane_mask(), probe) != 0u;
        dark = __ballot_sync(refr_lane_mask(), dark) == refr_lane_mask();
    }
    if (dark && !m.cells) {
        if (!last)
            refr_dark_tau<Shared>(sum, ray, path, m, optics, w);
        return 0;
    }

    int found = 0;
    float xa = path.start();
    const float x_end = path.end();
    if (probe) {
        float before = xa;
        float g_before = refr_gap<Shared>(ray, path, xa, w);
        bool bright = g_before >= 0.f;
        for (int i = 1; i <= REFR_PROBES; ++i) {
            const float x = i == REFR_PROBES ? x_end : path.start() + (float)i / REFR_PROBES;
            const float g_x = refr_gap<Shared>(ray, path, x, w);
            const bool lit = g_x >= 0.f;
            if (lit != bright) {
                const float root = refr_find_root(ray, path, before, x, g_before, g_x, bright);
                refr_segment<false>(sum, ray, path, xa, root, B, dl, pu, m, optics, w);
                xa = fmaxf(xa, root);
                bright = lit;
                ++found;
            }
            before = x;
            g_before = g_x;
        }
    }
    if constexpr (Shared) {
        if (!probe || __ballot_sync(refr_lane_mask(), found != 0) == 0u) {
            refr_segment<true>(sum, ray, path, xa, x_end, B, dl, pu, m, optics, w);
            return found;
        }
    }
    refr_segment<false>(sum, ray, path, xa, x_end, B, dl, pu, m, optics, w);
    return found;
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
    const int cell = cell_for_ray(cell_off, ncell, index);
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
    for (int64_t seg = first; seg < last; ++seg) {
        const PathSegment path =
            path_segment(p, ray_geometry[index], edges + seg, (lower[index] >> (seg - first)) & 1);
        if (!(path.length > 0.f))
            continue;
        if constexpr (!K_FIRST) {
            refr_segment<false>(sum, ray, path, path.start(), path.end(), B, dl, pu, medium, optics, w);
        } else if (FW == 15 && !curved) {
            found += refr_first_segment<true>(sum, ray, path, B, dl, pu, medium, optics,
                                               false, seg + 1 == last, w);
        } else {
            found += refr_first_segment<false>(sum, ray, path, B, dl, pu, medium, optics,
                                                curved, seg + 1 == last, w);
        }
    }
    for (int k = 0; k < 4; k++)
        out[(local * FW + w) * 4 + k] = sum.total[k];
    if (crossings)
        crossings[local * FW + w] = found;
}
