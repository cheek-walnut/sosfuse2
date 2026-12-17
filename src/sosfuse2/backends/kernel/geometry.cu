// ---- Quadrature point geometry ----
// Start with PathSegment in optical_depth.cu and PointData in samples.cu.
// Each point routine fills the fields its transport path consumes. ir indexes height and j indexes angle.
// Check frame_terms and sample in numpy_reference.py when changing rotations or weights.

#ifndef LUT_ONLY

#define POINT_INLINE __noinline__
template <bool Refracted = false, class Record>
__device__ POINT_INLINE void
point(Record &s, const float *p, const float *d, const float *B, const float *dl, float st,
      const PathSegment &path, float gu, float gw, const float *hgrid, int nh,
      const float *chi, int nc, ProfileParams profile, const float *sun_h, int nsh,
      const float *sun_col, int nsx, bool first, const float *st_sun_col = nullptr,
      const PathPoint *refracted_point = nullptr) {
    const PathPoint pt = Refracted ? *refracted_point : path_point(p, d, path, gu);
    const float sh = pt.h, rho = pt.rho, cx = pt.cx, sx = pt.sx;
    s.h = sh;
    s.ds = (2.f * path.length) * ((path.lower ? gu : 1.f - gu) * gw);
    s.cs = clip(pt.z / (6371.f + sh), -1.f, 1.f);
    float angle = atan2f(rho, pt.z);
    int ir = search(hgrid, nh, s.h), j = search(chi, nc, angle);
    s.ir = ir;
    float ah = clip((s.h - hgrid[ir]) / (hgrid[ir + 1] - hgrid[ir]), 0, 1),
          ac = clip((angle - chi[j]) / (chi[j + 1] - chi[j]), 0, 1);
    angle = chi[j] + ac * (chi[j + 1] - chi[j]);
    float sn = sinf(angle), cc = cosf(angle);
    float Q[9] = {-cc * cx, sx, sn * cx, -cc * sx, -cx, sn * sx, sn, 0, cc}, A[9] = {}, dot[3] = {},
          kk[9];
    for (int k = 0; k < 3; k++)
        for (int col = 0; col < 3; col++) {
            dot[col] += d[k] * Q[3 * k + col];
            for (int row = 0; row < 3; row++)
                A[3 * row + col] += B[3 * k + row] * Q[3 * k + col];
        }
    for (int row = 0; row < 3; row++)
        for (int col = 0; col < 3; col++)
            kk[3 * row + col] = A[3 * row + col] - dl[row] * dot[col];
    const int ii[4] = {0, 1, 2, 0}, jj[4] = {0, 1, 2, 2};
    for (int u2 = 0; u2 < 4; u2++) {
        int i = ii[u2], z = jj[u2];
        s.T[4 * u2] = kk[3 * i] * kk[3 * z];
        s.T[4 * u2 + 1] = kk[3 * i + 1] * kk[3 * z + 1];
        s.T[4 * u2 + 2] = kk[3 * i + 2] * kk[3 * z + 2];
        s.T[4 * u2 + 3] = kk[3 * i] * kk[3 * z + 2] + kk[3 * i + 2] * kk[3 * z];
    }
    float cp = st > 1e-12f ? clip((d[0] * cx + d[1] * sx) / st, -1, 1) : 1.f;
    s.cm[0] = 1;
    s.cm[1] = cp;
    for (int m = 2; m <= 32; m++)
        s.cm[m] = (2.f * cp) * s.cm[m - 1] - s.cm[m - 2];
    s.sw[0] = (1.f - ah) * (1.f - ac);
    s.sw[1] = (1.f - ah) * ac;
    s.sw[2] = ah * (1.f - ac);
    s.sw[3] = ah * ac;
    s.cell[0] = ir * nc + j;
    s.cell[1] = s.cell[0] + 1;
    s.cell[2] = s.cell[0] + nc;
    s.cell[3] = s.cell[2] + 1;
    {
        float pst;
        profile_at(s.h, profile, s.prof, pst);
        if constexpr (ProfilePolicy::strato)
            s.st_prof = pst;
    }
    if (first) {
        s.mu = dot[2];
        s.exd = dot[0];
        s.eyd = dot[1];
        if constexpr (Refracted) return;  // Solar columns follow the wavelength-specific beam.
        s.lit = path.lit(pt.x);
        float x = s.lit ? solar_coordinate(sh, pt.z) : 0.f;
        int ih = search(sun_h, nsh, s.h);
        float ar = (s.h - sun_h[ih]) / (sun_h[ih + 1] - sun_h[ih]);
        float f = x * (nsx - 1);
        int ic = max(0, min(nsx - 2, (int)f));
        float br = f - (float)ic;
        for (int k = 0; k < NCOMP; k++) {
            float col = ((1.f - ar) * (1.f - br)) * sun_col[(ih * nsx + ic) * NCOMP + k];
            col += (ar * (1.f - br)) * sun_col[((ih + 1) * nsx + ic) * NCOMP + k];
            col += ((1.f - ar) * br) * sun_col[(ih * nsx + ic + 1) * NCOMP + k];
            col += (ar * br) * sun_col[((ih + 1) * nsx + ic + 1) * NCOMP + k];
            s.sc[k] = col;
        }
#ifdef LAYERED_AIR
        AirLayers layers = air_layers(sun_h + nsh);
        s.sc[0] = layer_sun_column(sh, pt.z, layers);
        if (layers.absorption) {
            layers.air = layers.absorption;
            s.sc[2] = layer_sun_column(sh, pt.z, layers);
        }
#endif
        if constexpr (ProfilePolicy::strato) {
            float col = ((1.f - ar) * (1.f - br)) * st_sun_col[ih * nsx + ic];
            col += (ar * (1.f - br)) * st_sun_col[(ih + 1) * nsx + ic];
            col += ((1.f - ar) * br) * st_sun_col[ih * nsx + ic + 1];
            col += (ar * br) * st_sun_col[(ih + 1) * nsx + ic + 1];
            s.st_sc = col;
        }
    }
}

// Compact, float4-aligned sample for batched warm transport.
struct __align__(16) WarmPoint {
    float T[16], sw[4];
    int cell[4];
    float prof[NCOMP];
    int ir;
    float h, ds, cp;
#ifdef STRATO
    float st_prof;
    float _pad[3];
#endif
};
static_assert(sizeof(WarmPoint) == 144
#ifdef STRATO
                                       + 16
#endif
              ,
              "E_WARMPOINT_LAYOUT");

__device__ POINT_INLINE float point_warm(WarmPoint &s, const float *p, const float *d, const float *B,
                                      const float *dl, float st, const PathSegment &path,
                                      float gu, float gw, const float *hgrid, int nh,
                                      const float *chi, int nc, ProfileParams profile) {
    const PathPoint pt = path_point(p, d, path, gu);
    const float sh = pt.h, rho = pt.rho, cx = pt.cx, sx = pt.sx;
    s.h = sh;
    s.ds = (2.f * path.length) * ((path.lower ? gu : 1.f - gu) * gw);
    float angle = atan2f(rho, pt.z);
    int ir = search(hgrid, nh, sh), j = search(chi, nc, angle);
    s.ir = ir;
    float ah = clip((sh - hgrid[ir]) / (hgrid[ir + 1] - hgrid[ir]), 0, 1),
          ac = clip((angle - chi[j]) / (chi[j + 1] - chi[j]), 0, 1);
    angle = chi[j] + ac * (chi[j + 1] - chi[j]);
    float sn = sinf(angle), cc = cosf(angle);
    float Q[9] = {-cc * cx, sx, sn * cx, -cc * sx, -cx, sn * sx, sn, 0, cc}, A[9] = {}, dot[3] = {},
          kk[9];
#pragma unroll
    for (int k = 0; k < 3; k++)
#pragma unroll
        for (int col = 0; col < 3; col++) {
            dot[col] += d[k] * Q[3 * k + col];
#pragma unroll
            for (int row = 0; row < 3; row++)
                A[3 * row + col] += B[3 * k + row] * Q[3 * k + col];
        }
#pragma unroll
    for (int row = 0; row < 3; row++)
#pragma unroll
        for (int col = 0; col < 3; col++)
            kk[3 * row + col] = A[3 * row + col] - dl[row] * dot[col];
    const int ii[4] = {0, 1, 2, 0}, jj[4] = {0, 1, 2, 2};
#pragma unroll
    for (int u2 = 0; u2 < 4; u2++) {
        int i = ii[u2], z = jj[u2];
        s.T[4 * u2] = kk[3 * i] * kk[3 * z];
        s.T[4 * u2 + 1] = kk[3 * i + 1] * kk[3 * z + 1];
        s.T[4 * u2 + 2] = kk[3 * i + 2] * kk[3 * z + 2];
        s.T[4 * u2 + 3] = kk[3 * i] * kk[3 * z + 2] + kk[3 * i + 2] * kk[3 * z];
    }
    s.cp = st > 1e-12f ? clip((d[0] * cx + d[1] * sx) / st, -1, 1) : 1.f;
    s.sw[0] = (1.f - ah) * (1.f - ac);
    s.sw[1] = (1.f - ah) * ac;
    s.sw[2] = ah * (1.f - ac);
    s.sw[3] = ah * ac;
    s.cell[0] = ir * nc + j;
    s.cell[1] = s.cell[0] + 1;
    s.cell[2] = s.cell[0] + nc;
    s.cell[3] = s.cell[2] + 1;
    float pst;
    profile_at(sh, profile, s.prof, pst);
#ifdef STRATO
    s.st_prof = pst;
#endif
    return pt.x;
}

// Compact batched sample for the chunked-VPROD fast slim consumer (16-byte aligned).
struct __align__(16) SlimPoint {
    float T[16], sw[4], trace[4];
    int cell[4];
    float prof[NCOMP];
    float st_prof;
    float ds;
    int ir;
    float dens[4];
};
static_assert(sizeof(SlimPoint) == 160, "E_SLIMPOINT_LAYOUT");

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
#else
// FP32 natural log for normal positive inputs. Sampled host error peaked at 1.38 ULP.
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

// FP32 exponential for x in (-85, 0]. Sampled host error peaked at 1.28 ULP.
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

__device__ __forceinline__ float point_slim(SlimPoint &s, const float *__restrict__ p, const float *__restrict__ d,
                                      const float *__restrict__ projected,
                                      const PathSegment &path, float gu, float gw,
                                      const float *__restrict__ hgrid, int nh,
                                      const float *__restrict__ chi, int nc,
                                      float d0_n, float d1_n, bool has_st, float *__restrict__ phi_knots, int lane,
                                      float &out_h) {
    const PathCell cell = path_cell(p, d, path, gu, hgrid, nh, chi, nc);
    const float sh = cell.point.h, cx = cell.point.cx, sx = cell.point.sx;
    out_h = sh;
    s.ds = (2.f * path.length) * ((path.lower ? gu : 1.f - gu) * gw);
#ifdef SH_ANGLE_BINS
    const float cp = has_st ? clip(fmaf(d0_n, cx, d1_n * sx), -1.f, 1.f) : 1.f;
    phi_knots[lane] = acosf(cp) * (SH_ANGLE_BINS / (float)PI);
#endif
    float angle = cell.angle;
    const int ir = cell.ir, j = cell.j;
    s.ir = ir;
    const float dh = hgrid[ir + 1] - hgrid[ir], dchi = chi[j + 1] - chi[j];
    float ah = clip((sh - hgrid[ir]) / dh, 0.f, 1.f),
          ac = clip((angle - chi[j]) / dchi, 0.f, 1.f);
    // sin(chi) and cos(chi) are the cylindrical radius and z divided by
    // the spherical radius. Use the grid endpoint frame when chi is clamped.
    float sn, cc;
    if (angle >= chi[0] && angle <= chi[nc - 1]) {
        const float inv_radius = 1.f / sqrtf(fmaf(cell.point.z, cell.point.z, cell.point.rho * cell.point.rho));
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
        const float bx = projected[row], by = projected[3 + row], bz = projected[6 + row];
        const float radial = fmaf(bx, cx, by * sx);
        kk[3 * row] = fmaf(bz, sn, -cc * radial);
        kk[3 * row + 1] = fmaf(bx, sx, -by * cx);
        kk[3 * row + 2] = fmaf(bz, cc, sn * radial);
    }
    const int ii[4] = {0, 1, 2, 0}, jj[4] = {0, 1, 2, 2};
#pragma unroll
    for (int u2 = 0; u2 < 4; u2++) {
        int i = ii[u2], z = jj[u2];
        s.T[4 * u2] = kk[3 * i] * kk[3 * z];
        s.T[4 * u2 + 1] = kk[3 * i + 1] * kk[3 * z + 1];
        s.T[4 * u2 + 2] = kk[3 * i + 2] * kk[3 * z + 2];
        s.T[4 * u2 + 3] = fmaf(kk[3 * i], kk[3 * z + 2], kk[3 * i + 2] * kk[3 * z]);
    }
    const float om_ah = 1.f - ah, om_ac = 1.f - ac;
    s.sw[0] = om_ah * om_ac;
    s.sw[1] = om_ah * ac;
    s.sw[2] = ah * om_ac;
    s.sw[3] = ah * ac;
    s.cell[0] = ir * nc + j;
    s.cell[1] = s.cell[0] + 1;
    s.cell[2] = s.cell[0] + nc;
    s.cell[3] = s.cell[2] + 1;
    return cell.point.x;
}

// Compact batched sample for first-light phase 0 (176 B, 16-byte aligned, no dead cm[33]).
struct __align__(16) FirstPoint {
    float T[16], sw[4];
    int cell[4];
    float prof[NCOMP], sc[NCOMP];
    float h, ds, mu, exd, eyd;
    int ir, lit;
#ifdef STRATO
    float st_prof, st_sc;
#else
    int pad[2];
#endif
};
static_assert(sizeof(FirstPoint) == 176, "E_FIRSTPOINT_LAYOUT");

__device__ POINT_INLINE float point_first(FirstPoint &s, const float *p, const float *d,
                                       const float *B, const float *dl, const PathSegment &path,
                                       float gu, float gw, const float *hgrid, int nh,
                                       const float *chi, int nc, ProfileParams profile,
                                       const float *sun_h, int nsh, const float *sun_col, int nsx,
                                       const float *st_sun_col = nullptr, float table_scale = 0.f) {
    const PathPoint pt = path_point(p, d, path, gu);
    const float sh = pt.h, rho = pt.rho, cx = pt.cx, sx = pt.sx;
    s.h = sh;
    s.ds = (2.f * path.length) * ((path.lower ? gu : 1.f - gu) * gw);
    float angle = atan2f(rho, pt.z);
    int ir = search(hgrid, nh, sh), j = search(chi, nc, angle);
    s.ir = ir;
    float ah = clip((sh - hgrid[ir]) / (hgrid[ir + 1] - hgrid[ir]), 0, 1),
          ac = clip((angle - chi[j]) / (chi[j + 1] - chi[j]), 0, 1);
    angle = chi[j] + ac * (chi[j + 1] - chi[j]);
#ifdef __CUDA_ARCH__
    float sn, cc;
    sincosf(angle, &sn, &cc);
#else
    float sn = sinf(angle), cc = cosf(angle);
#endif
    float Q[9] = {-cc * cx, sx, sn * cx, -cc * sx, -cx, sn * sx, sn, 0, cc}, A[9] = {}, dot[3] = {},
          kk[9];
#pragma unroll
    for (int k = 0; k < 3; k++)
#pragma unroll
        for (int col = 0; col < 3; col++) {
            dot[col] += d[k] * Q[3 * k + col];
#pragma unroll
            for (int row = 0; row < 3; row++)
                A[3 * row + col] += B[3 * k + row] * Q[3 * k + col];
        }
#pragma unroll
    for (int row = 0; row < 3; row++)
#pragma unroll
        for (int col = 0; col < 3; col++)
            kk[3 * row + col] = A[3 * row + col] - dl[row] * dot[col];
    const int ii[4] = {0, 1, 2, 0}, jj[4] = {0, 1, 2, 2};
#pragma unroll
    for (int u2 = 0; u2 < 4; u2++) {
        int i = ii[u2], z = jj[u2];
        s.T[4 * u2] = kk[3 * i] * kk[3 * z];
        s.T[4 * u2 + 1] = kk[3 * i + 1] * kk[3 * z + 1];
        s.T[4 * u2 + 2] = kk[3 * i + 2] * kk[3 * z + 2];
        s.T[4 * u2 + 3] = kk[3 * i] * kk[3 * z + 2] + kk[3 * i + 2] * kk[3 * z];
    }
    s.sw[0] = (1.f - ah) * (1.f - ac);
    s.sw[1] = (1.f - ah) * ac;
    s.sw[2] = ah * (1.f - ac);
    s.sw[3] = ah * ac;
    s.cell[0] = ir * nc + j;
    s.cell[1] = s.cell[0] + 1;
    s.cell[2] = s.cell[0] + nc;
    s.cell[3] = s.cell[2] + 1;
    float pst;
    profile_at(sh, profile, s.prof, pst);
#ifdef STRATO
    s.st_prof = pst;
#endif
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
    if (s.lit) {
        float x = solar_coordinate(sh, pt.z);
        int ih = search(sun_h, nsh, sh);
        float ar = (sh - sun_h[ih]) / (sun_h[ih + 1] - sun_h[ih]);
        float f = x * (nsx - 1);
        int ic = max(0, min(nsx - 2, (int)f));
        float br = f - (float)ic;
        const float w00 = (1.f - ar) * (1.f - br), w10 = ar * (1.f - br), w01 = (1.f - ar) * br,
                    w11 = ar * br;
        const int i00 = (ih * nsx + ic) * NCOMP, i10 = ((ih + 1) * nsx + ic) * NCOMP,
                  i01 = (ih * nsx + ic + 1) * NCOMP, i11 = ((ih + 1) * nsx + ic + 1) * NCOMP;
#pragma unroll
        for (int k = 0; k < NCOMP; k++) {
            float col = w00 * sun_col[i00 + k];
            col += w10 * sun_col[i10 + k];
            col += w01 * sun_col[i01 + k];
            col += w11 * sun_col[i11 + k];
            s.sc[k] = col;
        }
#ifdef STRATO
        {
            float scol = w00 * st_sun_col[ih * nsx + ic];
            scol += w10 * st_sun_col[(ih + 1) * nsx + ic];
            scol += w01 * st_sun_col[ih * nsx + ic + 1];
            scol += w11 * st_sun_col[(ih + 1) * nsx + ic + 1];
            s.st_sc = scol;
        }
#endif
    }
    return pt.x;
}

// The split ray consumer needs only the compact fields below. The alignment allows
// vector loads of the four weights and cell indices through sample_views.cu.
struct __align__(16) PointM2 {
    float T[16], sw[4];
    int cell[4], ir;
    float h, ds;
};
static_assert(sizeof(PointM2) == 112, "E_POINTM2_LAYOUT");
__device__ POINT_INLINE void point_m2(PointM2 &s, const float *p, const float *d, const float *B,
                                      const float *dl, const PathSegment &path, float gu, float gw,
                                      const float *hgrid, int nh, const float *chi, int nc) {
    const PathPoint pt = path_point(p, d, path, gu);
    const float sh = pt.h, rho = pt.rho, cx = pt.cx, sx = pt.sx;
    s.h = sh;
    s.ds = (2.f * path.length) * ((path.lower ? gu : 1.f - gu) * gw);
    float angle = atan2f(rho, pt.z);
    int ir = search(hgrid, nh, sh), j = search(chi, nc, angle);
    s.ir = ir;
    float ah = clip((sh - hgrid[ir]) / (hgrid[ir + 1] - hgrid[ir]), 0, 1),
          ac = clip((angle - chi[j]) / (chi[j + 1] - chi[j]), 0, 1);
    angle = chi[j] + ac * (chi[j + 1] - chi[j]);
    float sn = sinf(angle), cc = cosf(angle);
    float Q[9] = {-cc * cx, sx, sn * cx, -cc * sx, -cx, sn * sx, sn, 0, cc}, A[9] = {}, dot[3] = {},
          kk[9];
    for (int k = 0; k < 3; k++)
        for (int col = 0; col < 3; col++) {
            dot[col] += d[k] * Q[3 * k + col];
            for (int row = 0; row < 3; row++)
                A[3 * row + col] += B[3 * k + row] * Q[3 * k + col];
        }
    for (int row = 0; row < 3; row++)
        for (int col = 0; col < 3; col++)
            kk[3 * row + col] = A[3 * row + col] - dl[row] * dot[col];
    const int ii[4] = {0, 1, 2, 0}, jj[4] = {0, 1, 2, 2};
    for (int u2 = 0; u2 < 4; u2++) {
        int i = ii[u2], z = jj[u2];
        s.T[4 * u2] = kk[3 * i] * kk[3 * z];
        s.T[4 * u2 + 1] = kk[3 * i + 1] * kk[3 * z + 1];
        s.T[4 * u2 + 2] = kk[3 * i + 2] * kk[3 * z + 2];
        s.T[4 * u2 + 3] = kk[3 * i] * kk[3 * z + 2] + kk[3 * i + 2] * kk[3 * z];
    }
    s.sw[0] = (1.f - ah) * (1.f - ac);
    s.sw[1] = (1.f - ah) * ac;
    s.sw[2] = ah * (1.f - ac);
    s.sw[3] = ah * ac;
    s.cell[0] = ir * nc + j;
    s.cell[1] = s.cell[0] + 1;
    s.cell[2] = s.cell[0] + nc;
    s.cell[3] = s.cell[2] + 1;
}
#endif // !LUT_ONLY
