#pragma once

// Spherical-shell ray geometry, segment traversal, point frames, bilinear stencils,
// solar column interpolation, and shared sample record layouts.
// Compare with backends/numpy_reference.py (path_point, sample, frame_terms, sun_columns).

#include "config.cuh"
#include "profiles.cuh"

// Geometry is in km. Each ray origin row is [x, y, z, height, radius].
struct RayGeometry {
    float pd, shadow_begin, shadow_end;
#ifdef LAYERED_AIR
    // Host FP64 seeds (solve/ray_bundle.py::layer_rays): gap to first boundary above tangent,
    // packed (256 * start_shell + above_boundary), and length of the first piece.
    float tangent_gap, shells, first_piece;
#endif
};

struct PathEdge {
    float t, signed_length;
};

struct PathSegment {
    float anchor, length, h0, r0;
    RayGeometry ray;
    bool lower, above;

    // Signed quadratic coordinate increasing along the ray in both orientations.
    __device__ float start() const { return lower ? 0.f : -1.f; }
    __device__ float end() const { return lower ? 1.f : 0.f; }
    __device__ float node(float u) const {
        const float v = lower ? u : 1.f - u;
        return lower ? v * v : -(v * v);
    }
    __device__ float distance(float x) const { return fmaf(length, x, anchor); }
    __device__ float width(float a, float b) const { return length * (b - a); }
    __device__ float height(float x) const {
        const float t = distance(x);
        const float diff = t * (2.f * ray.pd + t);
        const float r = sqrtf(fmaf(r0, r0, diff));
        return support_height(clip(h0 + diff / (r + r0), 0.f, TOP_KM), above);
    }
    __device__ bool lit(float x) const {
        const float offset = length * x;
        return !(offset > ray.shadow_begin - anchor && offset < ray.shadow_end - anchor);
    }
};

__device__ __forceinline__ PathSegment path_segment(const float *p, RayGeometry ray,
                                                    const PathEdge *edge, bool lower) {
    return {edge[lower ? 0 : 1].t, fabsf(edge->signed_length), p[3], p[4], ray,
            lower, edge->signed_length < 0.f};
}

struct PathPoint {
    float x, h, rho, z, cx, sx;
};

__device__ __forceinline__ PathPoint path_point(const float *p, const float *d,
                                                const PathSegment &path, float u) {
    const float x = path.node(u), t = path.distance(x);
    const float qx = fmaf(t, d[0], p[0]), qy = fmaf(t, d[1], p[1]);
    const float rho = hypotf(qx, qy);
    return {x, path.height(x), rho, fmaf(t, d[2], p[2]),
            rho > 1e-12f ? qx / rho : 1.f, rho > 1e-12f ? qy / rho : 0.f};
}

// Direct SH records and their consumer must address the exact same four source corners.
struct PathCell {
    PathPoint point;
    float angle;
    int ir, j;
};

__device__ __forceinline__ PathCell locate_cell(const PathPoint &pt, const float *h, int nh,
                                                const float *chi, int nc) {
    const float angle = atan2f(pt.rho, pt.z);
    return {pt, angle, search(h, nh, pt.h), search(chi, nc, angle)};
}

__device__ __forceinline__ PathCell path_cell(const float *p, const float *d,
                                              const PathSegment &path, float u, const float *h,
                                              int nh, const float *chi, int nc) {
    return locate_cell(path_point(p, d, path, u), h, nh, chi, nc);
}

__device__ __forceinline__ float solar_coordinate(float h, float z) {
    const float tangent_distance = sqrtf(h * (12742.f + h));
    return sqrtf(clip((z + tangent_distance) / ((6371.f + h) + tangent_distance), 0.f, 1.f));
}

__device__ __forceinline__ float beta_at(const PathSegment &path, float x,
                                         const ExtinctionParams &optics, int w) {
    float pr[NCOMP], pst;
    profile_at(path.height(x), optics.profile, pr, pst);
    return extinction_at(pr, pst, optics, w);
}

__device__ __forceinline__ float simpson_piece(const PathSegment &path, float x0, float x1,
                                               float b0, float b1, const ExtinctionParams &optics,
                                               int w) {
    const float bm = beta_at(path, (x0 + x1) * .5f, optics, w);
    return (path.width(x0, x1) / 6.f) * ((b0 + b1) + 4.f * bm);
}

// Binary search for the owner cell of an absolute ray index (offsets[0] <= ray < offsets[cells]).
__device__ __forceinline__ int cell_for_ray(const int64_t *offsets, int cells, int64_t ray) {
    int lo = 0, hi = cells - 1;
    while (lo < hi) {
        const int mid = lo + ((hi - lo + 1) >> 1);
        if (offsets[mid] <= ray)
            lo = mid;
        else
            hi = mid - 1;
    }
    return lo;
}

__device__ __forceinline__ int warp_cell_for_ray(const int64_t *offsets, int cells, int64_t ray,
                                                 int lane) {
    const int cell = lane == 0 ? cell_for_ray(offsets, cells, ray) : 0;
    return __shfl_sync(0xffffffffu, cell, 0);
}

struct RaySegments {
    const float *p, *d;
    const RayGeometry &geometry;
    const PathEdge *edges;
    uint32_t begin, end;
    const uint16_t *lower;

    // Visit every non-empty segment piece in distance order (subdividing at homogeneous shells when enabled).
    template <class Profile, class Integrate>
    __device__ __forceinline__ void visit(Profile &profile, bool first, int lane,
                                          Integrate integrate) const {
#ifdef LAYERED_AIR
        LayerWalk walk(air_layers(profile.aer2), p, d, geometry.pd, geometry.tangent_gap,
                       geometry.shells, geometry.first_piece, first, lane);
        uint32_t limit = end;
        while (limit > begin + 1 && fabsf(edges[limit - 2].signed_length) <= 1e-8f)
            --limit;
#else
        (void)profile;
        (void)first;
        (void)lane;
        const uint32_t limit = end;
#endif
        for (uint32_t seg = begin; seg + 1 < limit; ++seg) {
            if (fabsf(edges[seg].signed_length) <= 1e-8f)
                continue;
#ifdef LAYERED_AIR
            float from, length;
            int shell;
            bool low;
            while (walk.next(edges[seg + 1].t, seg + 2 == limit, from, length, shell, low)) {
                profile.layer_air = walk.layers.air[shell];
                profile.layer_absorption =
                    walk.layers.absorption ? walk.layers.absorption[shell] : -1.f;
                const PathSegment piece = {low ? from : from + length, length, p[3], p[4],
                                           geometry, low, edges[seg].signed_length < 0.f};
                integrate(seg, piece);
            }
#else
            const bool low = (*lower >> (seg - begin)) & 1;
            integrate(seg, path_segment(p, geometry, edges + seg, low));
#endif
        }
    }
};

// Bilinear (h, chi) stencil ordered (lo h, lo chi), (lo h, hi chi), (hi h, lo chi), (hi h, hi chi).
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

// Map symmetric Rayleigh tensor components (xx, yy, zz, xz) into the observer frame.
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

// Project B^T Q onto the plane normal to the ray, keeping Q^T d for first-light phase angles.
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
#ifdef STRATO
    s.st_prof = strato;
#endif
}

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
#ifdef STRATO
    {
        float col = w00 * st_sun_col[i00];
        col += w10 * st_sun_col[i10];
        col += w01 * st_sun_col[i00 + 1];
        col += w11 * st_sun_col[i10 + 1];
        s.st_sc = col;
    }
#else
    (void)st_sun_col;
#endif
}

template <class Record>
__device__ __forceinline__ void point_azimuth(Record &s, const PathPoint &pt, const float *d,
                                              float st) {
    const float cp = st > 1e-12f ? clip((d[0] * pt.cx + d[1] * pt.sx) / st, -1.f, 1.f) : 1.f;
    s.cm[0] = 1;
    s.cm[1] = cp;
    for (int m = 2; m <= 32; m++)
        s.cm[m] = (2.f * cp) * s.cm[m - 1] - s.cm[m - 2];
}

// Per-ray transverse projector and direct-light tensor, prepared once by lane 0.
struct RayFrame {
    float global_st;
    float dl[3], pu[4], sun[3], direct[4];

    __device__ __forceinline__ void project(const float *target, const float *d, const float *B) {
        for (int j = 0; j < 3; ++j) {
            float x = 0.f;
            for (int k = 0; k < 3; ++k)
                x += target[3 * k + j] * d[k];
            dl[j] = x;
        }
        pu[0] = 1.f - dl[0] * dl[0];
        pu[1] = 1.f - dl[1] * dl[1];
        pu[2] = 1.f - dl[2] * dl[2];
        pu[3] = -dl[0] * dl[2];
        const float sun_dot = (dl[0] * B[6] + dl[1] * B[7]) + dl[2] * B[8];
        for (int k = 0; k < 3; ++k)
            sun[k] = B[6 + k] - dl[k] * sun_dot;
        direct[0] = (pu[0] - sun[0] * sun[0]) / 2.f;
        direct[1] = (pu[1] - sun[1] * sun[1]) / 2.f;
        direct[2] = (pu[2] - sun[2] * sun[2]) / 2.f;
        direct[3] = (pu[3] - sun[0] * sun[2]) / 2.f;
    }
};
static_assert(sizeof(RayFrame) == RAY_CONST_F * sizeof(float), "E_RAY_FRAME_LAYOUT");

// Single-scattering Rayleigh + aerosol source shared by general and fast first light.
__device__ __forceinline__ void first_source(float *value, const float *pu, const float *direct,
                                             float mix, float ray, float beam, float strato_beam) {
#pragma unroll
    for (int k = 0; k < 4; ++k)
        value[k] = ray * (mix * (float)(3 / (8 * PI)) * direct[k] +
                          (1.f - mix) * (float)(1 / (8 * PI)) * pu[k]) +
                   (beam * pu[k]) / 2.f;
    if constexpr (ProfilePolicy::strato) {
#pragma unroll
        for (int k = 0; k < 4; ++k)
            value[k] += (strato_beam * pu[k]) / 2.f;
    }
}

// ---- Full sample records (used by fused_transport.cu and refracted.cu) ----

struct PointData {
    float T[16], cm[33], sw[4], prof[NCOMP], h, ds, cs;
    float mu, exd, eyd, sc[NCOMP];
    int cell[4], ir, lit;
#ifdef STRATO
    float st_prof, st_sc;
#endif
#ifdef AEROSOL_POL
    float cx, sx;  // solar azimuth of the point
#endif
};

struct Sample : PointData {
#ifdef STRATO
    float st_c32[4][FW];
#endif
    float val[FW][4];
    float c32[4][FW], att[FW];
};

#ifdef AEROSOL_POL
static_assert(sizeof(PointData) == 308 + 8 * ProfilePolicy::strato, "E_POINTDATA_LAYOUT");
#else
static_assert(sizeof(PointData) == 300 + 8 * ProfilePolicy::strato, "E_POINTDATA_LAYOUT");
#endif
static_assert(sizeof(Sample) == sizeof(PointData) + (36 + 16 * ProfilePolicy::strato) * FW,
              "E_SAMPLE_LAYOUT");

template <class Record>
__device__ __noinline__ void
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
#ifdef AEROSOL_POL
    s.cx = pt.cx;
    s.sx = pt.sx;
#endif
    point_profile(s, profile);
    if (first) {
        s.mu = dot[2];
        s.exd = dot[0];
        s.eyd = dot[1];
        s.lit = path.lit(pt.x);
        solar_columns(s, pt, sun_h, nsh, sun_col, nsx, st_sun_col);
    }
}

// Compact batched warm sample (16-byte aligned, used by fused_transport.cu -DFAST_WARM).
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
static_assert(sizeof(WarmPoint) == 144 + 16 * ProfilePolicy::strato, "E_WARMPOINT_LAYOUT");

__device__ __noinline__ float point_warm(WarmPoint &s, const float *p, const float *d,
                                         const float *B, const float *dl, float st,
                                         const PathSegment &path, float gu, float gw,
                                         const float *hgrid, int nh, const float *chi, int nc,
                                         ProfileParams profile) {
    const PathPoint pt = path_point(p, d, path, gu);
    s.h = pt.h;
    s.ds = (2.f * path.length) * ((path.lower ? gu : 1.f - gu) * gw);
    float dot[3] = {};
    point_frame(s, dot, pt, d, B, dl, hgrid, nh, chi, nc);
    s.cp = st > 1e-12f ? clip((d[0] * pt.cx + d[1] * pt.sx) / st, -1.f, 1.f) : 1.f;
    point_profile(s, profile);
    return pt.x;
}

// Compact split-ray sample (16-byte aligned, used by fused_transport.cu KSPLIT slimray).
struct __align__(16) PointM2 {
    float T[16], sw[4];
    int cell[4], ir;
    float h, ds;
};
static_assert(sizeof(PointM2) == 112, "E_POINTM2_LAYOUT");

__device__ __noinline__ void point_m2(PointM2 &s, const float *p, const float *d, const float *B,
                                      const float *dl, const PathSegment &path, float gu, float gw,
                                      const float *hgrid, int nh, const float *chi, int nc) {
    const PathPoint pt = path_point(p, d, path, gu);
    s.h = pt.h;
    s.ds = (2.f * path.length) * ((path.lower ? gu : 1.f - gu) * gw);
    float dot[3] = {};
    point_frame(s, dot, pt, d, B, dl, hgrid, nh, chi, nc);
}
