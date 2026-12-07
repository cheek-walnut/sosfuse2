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
#define REFR_BISECTIONS 26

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
    // Cosine of the refracted ground-grazing solar direction seen from height h.
    __device__ float limb(float h, int lo) const {
        const float ar = (sqrtf(h) - root_height[lo]) / (root_height[lo + 1] - root_height[lo]);
        return -sqrtf(h * (12742.f + h)) / (6371.f + h) + shift[lo] + ar * (shift[lo + 1] - shift[lo]);
    }
    __device__ float irradiance(float h, float mu, const ExtinctionParams &optics, int wave,
                                float &bend) const {
        h = fminf(fmaxf(0.f, h), height[nh - 1]);
        const int lo = row(h);
        const float edge = limb(h, lo);
        bend = 0.f;
        if (mu < edge)
            return 0.f;
        const float a = (h - height[lo]) / (height[lo + 1] - height[lo]);
        const float x = sqrtf(fminf(1.f, fmaxf(0.f, (mu - edge) / (1.f - edge))));
        const float v = x * (float)(nx - 1);
        const int j = min(nx - 2, (int)v);
        const float b = (v * v - (float)(j * j)) / (float)(2 * j + 1);
        const float *low = fields + 8 * ((int64_t)lo * nx + j), *high = low + 8 * nx;
        float f[8];
        for (int k = 0; k < 8; ++k)
            f[k] = (1.f - a) * ((1.f - b) * low[k] + b * low[k + 8]) +
                   a * ((1.f - b) * high[k] + b * high[k + 8]);
        bend = f[0];
        const float v0 = x * (float)(bx - 1);
        const int i = search(base_h, bh, h), j0 = min(bx - 2, (int)v0);
        const float fh = (h - base_h[i]) / (base_h[i + 1] - base_h[i]), fx = v0 - (float)j0;
        float od = 0.f;
        for (int k = 0; k < NCOMP + (int)ProfilePolicy::strato; ++k) {
            const int stride = k == NCOMP ? 1 : NCOMP;
            const float *p = (k == NCOMP ? base_st : base + k) + (i * bx + j0) * stride;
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

    __device__ RefrKnot at(float t, int height_row) const {
        if (!count)
            return {0.f, 0.f, 1.f, 1.f};
        const float *last = rows + 5 * (count - 1);
        if (count == 1 || t <= rows[0])
            return {rows[1], rows[2], rows[3], rows[4]};
        if (t >= last[0])
            return {last[1], last[2], last[3], last[4]};
        // The knots follow the height axis, so the table row of the point locates the interval.
        // Every call searches from its own estimate; no position is carried between calls.
        int i = min(count - 2, max(0, height_row - first_row));
        while (i > 0 && rows[5 * i] > t)
            --i;
        while (i < count - 2 && rows[5 * (i + 1)] <= t)
            ++i;
        const float *a = rows + 5 * i, *b = a + 5;
        const float f = (t - a[0]) / (b[0] - a[0]);
        return {a[1] + f * (b[1] - a[1]), a[2] + f * (b[2] - a[2]), a[3] + f * (b[3] - a[3]),
                a[4] + f * (b[4] - a[4])};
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
// Position at signed fraction x of a segment. The height comes from the difference of squared
// radii, which is exact where the radius itself has no digits left for the altitude.
__device__ __forceinline__ RefrPlace refr_place(const RefrRay &ray, const PathSegment &path, float x) {
    RefrPlace q;
    q.t = path.distance(x);
    const float diff = q.t * (2.f * path.ray.pd + q.t);
    const float r = sqrtf(fmaf(path.r0, path.r0, diff));
    q.h = clip(path.h0 + diff / (r + path.r0), 0.f, TOP_KM);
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
    const RefrPlace q = refr_place(ray, path, x);
    return q.z / (6371.f + q.h) - ray.sun.limb(q.h, q.row);
}
__device__ __forceinline__ float refr_beta(const RefrRay &ray, const PathSegment &path, float x,
                                           const ExtinctionParams &optics, int w) {
    float b = beta_at(path, x, optics, w);
    if (ray.curve.count) {
        const float t = path.distance(x), diff = t * (2.f * path.ray.pd + t);
        const float r = sqrtf(fmaf(path.r0, path.r0, diff));
        const float h = clip(path.h0 + diff / (r + path.r0), 0.f, TOP_KM);
        b *= ray.curve.at(t, ray.sun.row(fminf(h, ray.sun.height[ray.sun.nh - 1]))).stretch;
    }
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
    bool cells;
};
struct RefrSum {
    float total[4], error[4], tau, tc;
};

// Gauss nodes between fractions xa < xb of one geometric segment. The Simpson optical depth,
// node placement and weights are those of the straight transport on the shortened segment.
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
    const bool curved = ray.curve.count > 0;
    float x0 = path.start(), b0 = refr_beta(ray, path, x0, optics, w), acc = 0.f;
    for (int step = 0; step < m.nq; ++step) {
        const float gu = m.u[step], x = path.node(gu);
        const RefrPlace q = refr_place(ray, path, x);
        float d[3] = {ray.d[0], ray.d[1], ray.d[2]}, B[9];
        for (int k = 0; k < 9; ++k)
            B[k] = B0[k];
        if (curved) {
            refr_rotate(ray.axis, q.knot.turn, ray.d, d);
            for (int k = 0; k < 3; ++k) {
                const float column[3] = {B0[k], B0[3 + k], B0[6 + k]};
                float turned[3];
                refr_rotate(ray.axis, q.knot.turn, column, turned);
                B[k] = turned[0], B[3 + k] = turned[1], B[6 + k] = turned[2];
            }
        }
        PointData s;
        float stprof = 0.f;
        if (m.cells) {
            const PathPoint pt = {x, q.h, q.rho, q.z, q.cx, q.sx};
            const PathSegment unused = {};
            const float st = sqrtf(fmaxf(0.f, 1.f - d[2] * d[2]));
            point<true>(s, nullptr, d, B, dl, st, unused, 0.f, 0.f, m.h, m.nh, m.chi, m.nc,
                        optics.profile, nullptr, 0, nullptr, 0, true, nullptr, &pt);
        } else {
            s.h = q.h;
            profile_at(q.h, optics.profile, s.prof, stprof);
        }
#ifdef STRATO
        if (m.cells)
            stprof = s.st_prof;
#endif
        const float b1 = extinction_at(s.prof, stprof, optics, w) * q.knot.stretch;
        const float bm = refr_beta(ray, path, .5f * (x0 + x), optics, w);
        acc += (path.width(x0, x) / 6.f) * ((b0 + b1) + 4.f * bm);
        const float index_ratio = curved ? ray.curve.rows[4] / q.knot.n : 1.f;
        const float att = ((2.f * path.length) * ((path.lower ? gu : 1.f - gu) * m.wu[step])) *
                          (q.knot.stretch * index_ratio * index_ratio) * expf(-((sum.tau - sum.tc) + acc));
        b0 = b1;
        x0 = x;
        float val[4] = {}, logs = 0.f, wg = 0.f, am = 0.f;
        if constexpr (K_FIRST) {
            float bend = 0.f;
            const float light = ray.sun.irradiance(q.h, q.z / (6371.f + q.h), optics, w, bend);
            float ground = 0.f, sg = 0.f, mu = 0.f, e[3] = {};
            if (light > 0.f) {
                const float sb = sinf(bend), half = sinf(.5f * bend);
                const float ux = q.cx * sb, uy = q.sx * sb, uz = 1.f - 2.f * half * half;
                mu = clip(d[0] * ux + d[1] * uy + d[2] * uz, -1.f, 1.f);
                for (int k = 0; k < 3; k++)
                    e[k] = B[k] * ux + B[3 + k] * uy + B[6 + k] * uz - dl[k] * mu;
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
            for (int k = 0; k < 4; k++) {
                const float direct = .5f * (pu[k] - e[ii[k]] * e[jj[k]]);
                val[k] = rayleigh * (m.mix * (3.f / (8 * PI)) * direct +
                                     (1.f - m.mix) * (1.f / (8 * PI)) * pu[k]) +
                         aerosol * pu[k] * .5f;
            }
        }
        if (m.cells) {
            // Spherical-harmonic sums of the four corner cells, one order m at a time.
            float sh[4] = {}, sh_st[4] = {};
            if constexpr (!K_FIRST) {
                const float zmu = clip(d[2], -1.f, 1.f), st = sqrtf(fmaxf(0.f, 1.f - d[2] * d[2]));
                const float *coefficient[4], *strato[4];
                for (int c = 0; c < 4; c++) {
                    const float *rm = m.src + (int64_t)s.cell[c] * stride * FW + w;
                    coefficient[c] = m.combined ? m.combined + (int64_t)s.cell[c] * K * FW + w : rm + 10 * FW;
                    strato[c] = rm + (10 + K) * FW;
                }
                float diag = 1 / sqrtf(4 * PI);
                for (int mm = 0; mm <= SH_L; mm++) {
                    if (mm)
                        diag = (diag * m.dd[mm]) * st;
                    const float mult = mm ? sqrtf(2.f) : 1.f;
                    float z0 = diag, z1 = (sqrtf(2.f * mm + 3) * zmu) * z0, part[4] = {}, part_st[4] = {};
                    for (int l = mm; l <= SH_L; l++) {
                        const int k = ix(l, mm);
                        float y = z0;
                        if (l == mm + 1)
                            y = z1;
                        else if (l > mm + 1) {
                            y = (m.aa[k] * zmu) * z1 - m.bb[k] * z0;
                            z0 = z1;
                            z1 = y;
                        }
                        y *= mult;
                        for (int c = 0; c < 4; c++) {
                            part[c] += y * coefficient[c][(int64_t)k * FW];
                            if constexpr (ProfilePolicy::strato)
                                if (!m.combined)
                                    part_st[c] += y * strato[c][(int64_t)k * FW];
                        }
                    }
                    for (int c = 0; c < 4; c++) {
                        sh[c] += s.cm[mm] * part[c];
                        sh_st[c] += s.cm[mm] * part_st[c];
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
    acc += (path.width(x0, x1) / 6.f) *
           ((b0 + refr_beta(ray, path, x1, optics, w)) + 4.f * refr_beta(ray, path, .5f * (x0 + x1), optics, w));
    kah(sum.tau, sum.tc, acc);
}

// mode bit 0: curved view paths (ray_class, ray_axis and knots are read).
// mode bit 1: direct beam only; the ground-reflected terms come from the straight transport.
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
    if (mode & 1) {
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
                               aerosol_g, mix, st_sca, st_chi, st_density, src, combined, !(mode & 2)};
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
        float xa = path.start();
        if constexpr (K_FIRST) {
            // Split where the direct beam crosses the refracted limb of this wavelength. Probes at
            // sixteenths also find an interval with two crossings of opposite sense.
            float before = xa;
            bool bright = refr_gap(ray, path, xa) >= 0.f;
            for (int i = 1; i <= REFR_PROBES; ++i) {
                const float x = i == REFR_PROBES ? path.end() : path.start() + (float)i / REFR_PROBES;
                const bool lit = refr_gap(ray, path, x) >= 0.f;
                if (lit != bright) {
                    float lo = before, hi = x;
                    for (int step = 0; step < REFR_BISECTIONS; ++step) {
                        const float middle = .5f * (lo + hi);
                        if ((refr_gap(ray, path, middle) >= 0.f) == bright)
                            lo = middle;
                        else
                            hi = middle;
                    }
                    const float root = .5f * (lo + hi);
                    refr_segment(sum, ray, path, xa, root, B, dl, pu, medium, optics, w);
                    xa = fmaxf(xa, root);
                    bright = lit;
                    ++found;
                }
                before = x;
            }
        }
        refr_segment(sum, ray, path, xa, path.end(), B, dl, pu, medium, optics, w);
    }
    for (int k = 0; k < 4; k++)
        out[(local * FW + w) * 4 + k] = sum.total[k];
    if (crossings)
        crossings[local * FW + w] = found;
}
