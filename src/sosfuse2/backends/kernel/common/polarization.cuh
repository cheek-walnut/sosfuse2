#pragma once

// Linear polarization by aerosols, shared by fused_transport.cu and projection.cu.
// Read foundation/spin2.py for the modes and backends/numpy_polarization.py for the same steps in NumPy.
// Everything here compiles only for a state with polarized aerosols. A ray still carries four tensor
// components. The source and the moments gain 21 rows of E and B modes per aerosol layer.

#include "config.cuh"
#include "profiles.cuh"

#ifdef AEROSOL_POL

#if defined(SINV) || defined(FAST_WARM) || defined(FAST_FIRST) || defined(WARM_RAYSPLIT) ||        \
    defined(EXP_SECTION_CLOCKS) || defined(GROUND_SH_L)
#error "E_POL_BACKEND: polarized aerosols need the general transport"
#endif
#ifdef LAYERED_AIR
#error "E_POL_LAYERS: polarized aerosols do not support homogeneous shells"
#endif

// Azimuthal order of the E and B modes, and the E mode whose polar factors each one uses.
struct PolModeTable {
    unsigned char order[POL_MODES], polar[POL_MODES];
    __device__ constexpr PolModeTable() : order(), polar() {
        int e = 0, b = POL_E;
        for (int l = 2; l <= 4; ++l)
            for (int m = 0; m <= l; ++m) {
                order[e] = (unsigned char)m;
                polar[e] = (unsigned char)e;
                if (m) {
                    order[b] = (unsigned char)m;
                    polar[b] = (unsigned char)e;
                    ++b;
                }
                ++e;
            }
    }
};
__constant__ PolModeTable PM = PolModeTable();

// Q and U of each unit mode. The same numbers contract a source and project a ray.
struct PolWeights {
    float q[POL_MODES], u[POL_MODES];

    __device__ __forceinline__ void set(int mode, const float *W, const float *X, float cp, float sp) {
        float c = 1.f, s = 0.f;
        for (int m = 0; m < PM.order[mode]; ++m) {
            const float next = c * cp - s * sp;
            s = s * cp + c * sp;
            c = next;
        }
        const float w = W[PM.polar[mode]], x = X[PM.polar[mode]];
        q[mode] = mode < POL_E ? w * c : -(x * c);
        u[mode] = mode < POL_E ? -(x * s) : w * s;
    }
};

// Fixed along a straight ray. The solar axis itself takes azimuth zero, for the modes and the tensors alike.
struct PolRay {
    float W[POL_E], X[POL_E];
    float ex, ey;
    float t[3], p[3];  // theta and phi in the local frame
    int knot;  // interval of the P12 table at the scattering angle of direct sunlight
    float fraction;

    __device__ void locate(const float *d, const float *angles, int nodes) {
        const float angle = atan2f(hypotf(d[0], d[1]), d[2]);
        knot = search(angles, nodes, angle);
        fraction = clip((angle - angles[knot]) / (angles[knot + 1] - angles[knot]), 0.f, 1.f);
    }

    __device__ void set(const float *d, const float *target) {
        const float c = d[2], s = hypotf(d[0], d[1]);
        const bool axis = s <= 1e-12f;
        ex = axis ? 1.f : d[0] / s;
        ey = axis ? 0.f : d[1] / s;
        const float theta[3] = {c * ex, c * ey, -s}, phi[3] = {-ey, ex, 0.f};
        for (int i = 0; i < 3; ++i) {
            t[i] = p[i] = 0.f;
            for (int k = 0; k < 3; ++k) {
                t[i] += target[3 * k + i] * theta[k];
                p[i] += target[3 * k + i] * phi[k];
            }
        }
        // Closed forms with the factor 1/sqrt(pi); see polar_factors in foundation/spin2.py.
        const float c2 = c * c, s2 = s * s;
        W[0] = 0.3862742020f * s2;
        W[1] = 0.4460310290f * (c * s);
        W[2] = 0.2230155145f * (c2 + 1.f);
        W[3] = 1.0219854764f * (c * s2);
        W[4] = 0.4172238236f * (s * (3.f * c2 - 1.f));
        W[5] = 0.2638755154f * (c * (3.f * c2 - 1.f));
        W[6] = -0.3231801841f * (s * (c2 + 1.f));
        W[7] = 0.3345232718f * (s2 * (7.f * c2 - 1.f));
        W[8] = 0.4231421877f * (c * s * (7.f * c2 - 4.f));
        W[9] = 0.2992067103f * ((7.f * c2 - 6.f) * c2 + 1.f);
        W[10] = -1.1195289978f * (c2 * c * s);
        W[11] = 0.3958132730f * (s2 * (c2 + 1.f));
        X[0] = 0.f;
        X[1] = 0.4460310290f * s;
        X[2] = 0.4460310290f * c;
        X[3] = 0.f;
        X[4] = 0.8344476473f * (c * s);
        X[5] = 0.5277510307f * (2.f * c2 - 1.f);
        X[6] = -0.6463603682f * (c * s);
        X[7] = 0.f;
        X[8] = 0.2115710938f * (s * (7.f * c2 - 1.f));
        X[9] = 0.2992067103f * (c * (7.f * c2 - 5.f));
        X[10] = -0.5597644989f * (s * (3.f * c2 - 1.f));
        X[11] = 0.7916265461f * (c * s2);
    }

    // Add the traceless tensor of Q and U to the stored xx, yy, zz and xz.
    __device__ __forceinline__ void add(float *value, float q, float u) const {
        value[0] += .5f * q * (t[0] * t[0] - p[0] * p[0]) + u * (t[0] * p[0]);
        value[1] += .5f * q * (t[1] * t[1] - p[1] * p[1]) + u * (t[1] * p[1]);
        value[2] += .5f * q * (t[2] * t[2] - p[2] * p[2]) + u * (t[2] * p[2]);
        value[3] += .5f * q * (t[0] * t[2] - p[0] * p[2]) + .5f * u * (t[0] * p[2] + t[2] * p[0]);
    }
};

// Q and U of a finished ray as sums over its four stored components. J d = 0 gives the two missing
// components by a division by d_y. In the solar plane of the cell U vanishes and Q = I - 2 Jyy.
struct PolProjection {
    PolWeights modes;
    float q[4], u[4];

    __device__ static void recover(float *out, const float *dl, float xx, float yy, float zz, float xz,
                                   float xy, float yz) {
        const float a = xy / dl[1], b = yz / dl[1];
        out[0] = xx - a * dl[0];
        out[1] = yy;
        out[2] = zz - b * dl[2];
        out[3] = xz - (a * dl[2] + b * dl[0]);
    }

    __device__ void set_recovery(const PolRay &ray, const float *d, const float *target) {
        float dl[3] = {};
        for (int i = 0; i < 3; ++i)
            for (int k = 0; k < 3; ++k)
                dl[i] += target[3 * k + i] * d[k];
        if (fabsf(dl[1]) < 1e-4f) {
            q[0] = q[2] = 1.f;
            q[1] = -1.f;
            q[3] = u[0] = u[1] = u[2] = u[3] = 0.f;
            return;
        }
        const float *t = ray.t, *p = ray.p;
        recover(q, dl, t[0] * t[0] - p[0] * p[0], t[1] * t[1] - p[1] * p[1], t[2] * t[2] - p[2] * p[2],
                2.f * (t[0] * t[2] - p[0] * p[2]), 2.f * (t[0] * t[1] - p[0] * p[1]),
                2.f * (t[1] * t[2] - p[1] * p[2]));
        recover(u, dl, 2.f * t[0] * p[0], 2.f * t[1] * p[1], 2.f * t[2] * p[2],
                2.f * (t[0] * p[2] + t[2] * p[0]), 2.f * (t[0] * p[1] + t[1] * p[0]),
                2.f * (t[1] * p[2] + t[2] * p[1]));
    }

    // One warp fills one row: lane zero the ray and its recovery, then each lane its modes.
    __device__ __forceinline__ void prepare(PolRay &ray, const float *d, const float *target, int lane) {
        if (lane == 0) {
            ray.set(d, target);
            set_recovery(ray, d, target);
        }
        __syncwarp();
        if (lane < POL_MODES)
            modes.set(lane, ray.W, ray.X, ray.ex, ray.ey);
        __syncwarp();
    }

    __device__ __forceinline__ float moment(int mode, const float *component) const {
        const float Q = (component[0] * q[0] + component[1] * q[1]) + (component[2] * q[2] + component[3] * q[3]);
        const float U = (component[0] * u[0] + component[1] * u[1]) + (component[2] * u[2] + component[3] * u[3]);
        return modes.q[mode] * Q + modes.u[mode] * U;
    }
};

// Scratch of one warp.
struct PolScratch {
    PolRay ray;
    PolWeights point;
    PolProjection projection;
};
static_assert(sizeof(PolScratch) == POL_SCRATCH_F * sizeof(float), "E_POL_SCRATCH_LAYOUT");
#endif // AEROSOL_POL
