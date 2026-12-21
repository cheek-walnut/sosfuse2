// ---- Quadrature point geometry ----
// Start with PathSegment in optical_depth.cu and PointData in samples.cu.
// Each point routine fills the fields its transport path consumes. ir indexes height and j indexes angle.
// Check frame_terms and sample in numpy_reference.py when changing rotations or weights.

#ifndef LUT_ONLY

// The four corners are ordered (low h, low chi), (low h, high chi), then the same
// two angles at high h. The direct producer stores just cell[0] in its point record.
template <class Point>
__device__ __forceinline__ float point_stencil(Point &s, const PathCell &cell,
                                              const float *hgrid, const float *chi, int nc) {
    const int ir = cell.ir, j = cell.j;
    const float ah = clip((cell.point.h - hgrid[ir]) / (hgrid[ir + 1] - hgrid[ir]), 0.f, 1.f);
    const float ac = clip((cell.angle - chi[j]) / (chi[j + 1] - chi[j]), 0.f, 1.f);
    s.ir = ir;
    s.sw[0] = (1.f - ah) * (1.f - ac);
    s.sw[1] = (1.f - ah) * ac;
    s.sw[2] = ah * (1.f - ac);
    s.sw[3] = ah * ac;
    s.cell[0] = ir * nc + j;
    s.cell[1] = s.cell[0] + 1;
    s.cell[2] = s.cell[0] + nc;
    s.cell[3] = s.cell[2] + 1;
    return chi[j] + ac * (chi[j + 1] - chi[j]);
}

// Map the symmetric tensor components xx, yy, zz, xz into the observer frame.
// Only the slim consumer explicitly fuses the cross term. The other paths
// follow the compiler's --fmad setting, including when contraction is disabled.
template <bool UseFma>
__device__ __forceinline__ void rotation_tensor(float *tensor, const float *frame) {
    const int rows[4] = {0, 1, 2, 0}, cols[4] = {0, 1, 2, 2};
#pragma unroll
    for (int component = 0; component < 4; ++component) {
        const float *a = frame + 3 * rows[component];
        const float *b = frame + 3 * cols[component];
        float *out = tensor + 4 * component;
        out[0] = a[0] * b[0];
        out[1] = a[1] * b[1];
        out[2] = a[2] * b[2];
        if constexpr (UseFma)
            out[3] = fmaf(a[0], b[2], a[2] * b[0]);
        else
            out[3] = a[0] * b[2] + a[2] * b[0];
    }
}

// Q is the sample basis. Project B^T Q onto the plane normal to the ray,
// retaining Q^T d for first-light phase angles. The ray direction in B is dl.
template <bool JointTrig = false, class Point>
__device__ __forceinline__ void point_frame(Point &s, float *dot, const PathPoint &pt,
                                            const float *d, const float *B, const float *dl,
                                            const float *hgrid, int nh, const float *chi, int nc) {
    const PathCell cell = locate_cell(pt, hgrid, nh, chi, nc);
    const float angle = point_stencil(s, cell, hgrid, chi, nc);
    const float cx = pt.cx, sx = pt.sx;
    float sn, cc;
#ifdef __CUDA_ARCH__
    if constexpr (JointTrig)
        sincosf(angle, &sn, &cc);
    else
#endif
    {
        sn = sinf(angle);
        cc = cosf(angle);
    }
    const float Q[9] = {-cc * cx, sx, sn * cx, -cc * sx, -cx, sn * sx, sn, 0, cc};
    float A[9] = {}, frame[9];
#pragma unroll
    for (int k = 0; k < 3; ++k)
#pragma unroll
        for (int col = 0; col < 3; ++col) {
            dot[col] += d[k] * Q[3 * k + col];
#pragma unroll
            for (int row = 0; row < 3; ++row)
                A[3 * row + col] += B[3 * k + row] * Q[3 * k + col];
        }
#pragma unroll
    for (int row = 0; row < 3; ++row)
#pragma unroll
        for (int col = 0; col < 3; ++col)
            frame[3 * row + col] = A[3 * row + col] - dl[row] * dot[col];
    rotation_tensor<false>(s.T, frame);
}

template <class Point>
__device__ __forceinline__ void point_profile(Point &s, const ProfileParams &profile) {
    float strato;
    profile_at(s.h, profile, s.prof, strato);
    if constexpr (ProfilePolicy::strato)
        s.st_prof = strato;
}

// The solar table is indexed by height and tangent coordinate. Its column sum
// visits corners in a different order from the source interpolation above.
template <class Point>
__device__ __forceinline__ void solar_columns(Point &s, const PathPoint &pt, const float *sun_h,
                                              int nsh, const float *sun_col, int nsx,
                                              const float *st_sun_col) {
    const float x = s.lit ? solar_coordinate(pt.h, pt.z) : 0.f;
    const int ih = search(sun_h, nsh, pt.h);
    const float ar = (pt.h - sun_h[ih]) / (sun_h[ih + 1] - sun_h[ih]);
    const float f = x * (nsx - 1);
    const int ic = max(0, min(nsx - 2, (int)f));
    const float br = f - (float)ic;
    const float w00 = (1.f - ar) * (1.f - br), w10 = ar * (1.f - br);
    const float w01 = (1.f - ar) * br, w11 = ar * br;
    const int i00 = ih * nsx + ic, i10 = (ih + 1) * nsx + ic;
#pragma unroll
    for (int k = 0; k < NCOMP; ++k) {
        float col = w00 * sun_col[i00 * NCOMP + k];
        col += w10 * sun_col[i10 * NCOMP + k];
        col += w01 * sun_col[(i00 + 1) * NCOMP + k];
        col += w11 * sun_col[(i10 + 1) * NCOMP + k];
        s.sc[k] = col;
    }
#ifdef LAYERED_AIR
    AirLayers layers = air_layers(sun_h + nsh);
    s.sc[0] = layer_sun_column(pt.h, pt.z, layers);
    if (layers.absorption) {
        layers.air = layers.absorption;
        s.sc[2] = layer_sun_column(pt.h, pt.z, layers);
    }
#endif
    if constexpr (ProfilePolicy::strato) {
        float col = w00 * st_sun_col[i00];
        col += w10 * st_sun_col[i10];
        col += w01 * st_sun_col[i00 + 1];
        col += w11 * st_sun_col[i10 + 1];
        s.st_sc = col;
    }
}

// Both straight and refracted rays project the source in the local azimuth.
template <class Record>
__device__ __forceinline__ void point_azimuth(Record &s, const PathPoint &pt, const float *d, float st) {
    const float cp = st > 1e-12f ? clip((d[0] * pt.cx + d[1] * pt.sx) / st, -1.f, 1.f) : 1.f;
    s.cm[0] = 1;
    s.cm[1] = cp;
    for (int m = 2; m <= 32; m++)
        s.cm[m] = (2.f * cp) * s.cm[m - 1] - s.cm[m - 2];
}

#define POINT_INLINE __noinline__
template <class Record>
__device__ POINT_INLINE void
point(Record &s, const float *p, const float *d, const float *B, const float *dl, float st,
      const PathSegment &path, float gu, float gw, const float *hgrid, int nh,
      const float *chi, int nc, ProfileParams profile, const float *sun_h, int nsh,
      const float *sun_col, int nsx, bool first, const float *st_sun_col = nullptr) {
    const PathPoint pt = path_point(p, d, path, gu);
    s.h = pt.h;
    s.ds = (2.f * path.length) * ((path.lower ? gu : 1.f - gu) * gw);
    float dot[3] = {};
    point_frame(s, dot, pt, d, B, dl, hgrid, nh, chi, nc);
    s.cs = clip(pt.z / (6371.f + pt.h), -1.f, 1.f);
    point_azimuth(s, pt, d, st);
    point_profile(s, profile);
    if (first) {
        s.mu = dot[2];
        s.exd = dot[0];
        s.eyd = dot[1];
        s.lit = path.lit(pt.x);
        solar_columns(s, pt, sun_h, nsh, sun_col, nsx, st_sun_col);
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
    s.h = pt.h;
    s.ds = (2.f * path.length) * ((path.lower ? gu : 1.f - gu) * gw);
    float dot[3] = {};
    point_frame(s, dot, pt, d, B, dl, hgrid, nh, chi, nc);
    s.cp = st > 1e-12f ? clip((d[0] * pt.cx + d[1] * pt.sx) / st, -1.f, 1.f) : 1.f;
    point_profile(s, profile);
    return pt.x;
}

// Compact batched sample for the chunked-VPROD fast slim consumer (16-byte aligned).
struct __align__(16) SlimPoint {
    float T[16], sw[4], trace[4];
    int cell[4];
    float prof[NCOMP];
    float st_prof;
    float ds;
    // The direct consumer replaces the height index with two live-row
    // bits once the densities have been gathered.
    union {
        int ir;
        int live_rows;
    };
    float dens[4];
};
static_assert(sizeof(SlimPoint) == 160, "E_SLIMPOINT_LAYOUT");

// Project once per ray. The three local direction components belong to
// lane zero. Other lanes need only the projected basis and the four
// independent components of the transverse projector.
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
        const float bx = frame.projected[row], by = frame.projected[3 + row], bz = frame.projected[6 + row];
        const float radial = fmaf(bx, cx, by * sx);
        kk[3 * row] = fmaf(bz, sn, -cc * radial);
        kk[3 * row + 1] = fmaf(bx, sx, -by * cx);
        kk[3 * row + 2] = fmaf(bz, cc, sn * radial);
    }
    rotation_tensor<true>(s.T, kk);
    return {cell.point.x, cell.point.h, phi};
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
    s.h = pt.h;
    s.ds = (2.f * path.length) * ((path.lower ? gu : 1.f - gu) * gw);
    float dot[3] = {};
    point_frame(s, dot, pt, d, B, dl, hgrid, nh, chi, nc);
}
#undef POINT_INLINE
#endif // !LUT_ONLY
