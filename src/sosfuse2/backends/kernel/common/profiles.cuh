#pragma once

// Scalar helpers, atmospheric height profiles, extinction sums and phase-function lookups.
// Compare with backends/numpy_reference.py (profile_at, extinction_profile, hg, mie_phase).

#include "config.cuh"
#include "layers.cuh"

__device__ float clip(float x, float lo, float hi) {
    return fminf(hi, fmaxf(lo, x));
}

__device__ int search(const float *a, int n, float x) {
    int lo = 0, hi = n;
    while (lo < hi) {
        int m = (lo + hi) / 2;
        if (a[m] <= x)
            lo = m + 1;
        else
            hi = m;
    }
    return max(0, min(n - 2, lo - 1));
}

// Host supplies the domain top and uniform profile table grid (foundation/top.py).
#ifndef PROFILE_N
#define PROFILE_N 161
#endif
#ifndef PROFILE_INV
#define PROFILE_INV 2.f
#endif
#ifndef PROFILE_LAST
#define PROFILE_LAST 159
#endif
#ifndef TOP_KM
#define TOP_KM 80.f
#endif
#ifndef AIR_END_KM
#define AIR_END_KM TOP_KM
#endif
#ifndef LOWER_END_KM
#define LOWER_END_KM TOP_KM
#endif

// Component support is closed at its upper endpoint. Default 80 km domains clip;
// extended domains (> LOWER_END_KM) have finite support per species.
__device__ __forceinline__ bool support_extended() {
    return TOP_KM > LOWER_END_KM;
}
__device__ __forceinline__ float support_end(bool air) {
    return air ? AIR_END_KM : LOWER_END_KM;
}
__device__ __forceinline__ bool outside_support(float h, bool air) {
    return support_extended() && h > support_end(air);
}
__device__ __forceinline__ float support_value(float h, float value, bool air) {
    return outside_support(h, air) ? 0.f : value;
}
// Original shell intersections fix which side of LOWER_END_KM a segment belongs to.
__device__ __forceinline__ float support_height(float h, bool above) {
    if (!support_extended())
        return h;
    return above ? fmaxf(h, nextafterf(LOWER_END_KM, TOP_KM)) : fminf(h, LOWER_END_KM);
}
__device__ __forceinline__ float profile_coordinate(float h) {
    float x = clip(h, 0.f, TOP_KM) * PROFILE_INV;
    return x;
}

// Each bit marks a live height layer. Grids taller than 128 heights keep every layer live.
__device__ __forceinline__ bool layer_live(unsigned long long lo, unsigned long long hi, int ir) {
    return ir < 64 ? (((lo >> ir) & 1ull) != 0)
                   : (ir < 128 ? (((hi >> (ir - 64)) & 1ull) != 0) : true);
}

__device__ float profile_value(float h, const float *table, int k) {
    if (outside_support(h, k == 0))
        return 0.f;
    float x = profile_coordinate(h);
    int i = min((int)x, PROFILE_LAST);
    float f = x - (float)i;
    return table[i * 3 + k] + f * (table[(i + 1) * 3 + k] - table[i * 3 + k]);
}

// AEROSOL_2L appends 7 parameters after sun_h[0..nsh): [bl_top-w/2, 1/w, a_bl, k_bl, a_ft, k_ft, bl_top].
__device__ __forceinline__ float aerosol_two_layer(float h, const float *P) {
    float x = clip((h - P[0]) * P[1], 0.f, 1.f), s = x * x * (3.f - 2.f * x);
    return (P[2] * expf(-h * P[3])) * (1.f - s) +
           (P[4] * expf(-(fmaxf(h, P[0]) - P[6]) * P[5])) * s;
}

__device__ int ix(int l, int m) {
    return l * (l + 1) / 2 + m;
}

__device__ float hg(float u, float g) {
    float den = fmaxf(1e-20f, (1.f + g * g) - (2.f * g) * u);
    return (1.f - g * g) / ((float)(4 * PI) * (den * sqrtf(den)));
}

#define STRATO_LUT_BINS 16384
#define TROPO_LUT_BINS 16384

// Degree-32 Legendre phase expansion evaluated at one cosine node.
__device__ float strato_phase_node(float u, int w, const float *chi) {
    float p0 = 1.f, p1 = u, v = p0 * chi[w];
    v += p1 * chi[FW + w];
    for (int l = 2; l <= 32; l++) {
        float pn = ((float)(2 * l - 1) * u * p1 - (float)(l - 1) * p0) / (float)l;
        v += pn * chi[l * FW + w];
        p0 = p1;
        p1 = pn;
    }
    return v / (float)(4 * PI);
}

// Linear interpolation knot shared by both stratospheric and tropospheric Mie tables.
struct PhaseKnot {
    int index;
    float fraction;

    static __device__ PhaseKnot locate(float cosine, int bins) {
        const float x = (clip(cosine, -1.f, 1.f) + 1.f) * (float)(bins / 2);
        const int i = min((int)x, bins - 1);
        return {i, x - (float)i};
    }

    __device__ float read(const float *table, int w) const {
        const float a = table[index * FW + w], b = table[(index + 1) * FW + w];
        return a + fraction * (b - a);
    }
};
static_assert(sizeof(PhaseKnot) == 2 * sizeof(float) && alignof(PhaseKnot) == alignof(float),
              "E_PHASE_KNOT_LAYOUT");

__device__ float mie_phase(float u, int w, const float *chi) {
    return PhaseKnot::locate(u, STRATO_LUT_BINS).read(chi + 33 * FW, w);
}

__device__ float tropo_phase(float u, int w, const float *lut) {
    return PhaseKnot::locate(u, TROPO_LUT_BINS).read(lut, w);
}

// Keep kah() immediately after the phase helpers (tests/test_strato_precision.py boundary).
__device__ void kah(float &t, float &c, float v) {
    float y = v - c, z = t + y;
    c = (z - t) - y;
    t = z;
}

// Bitmask of height rows with non-negligible aerosol density (cutoff = SKIP_TAU * air).
struct LayerMask {
    unsigned long long lo, hi;

    __device__ __forceinline__ bool contains(int ir) const {
        return layer_live(lo, hi, ir);
    }

    static __device__ __forceinline__ LayerMask from_grid(int nh, int lane, const float *air,
                                                          const float *density,
                                                          const float *extra = nullptr) {
        if constexpr (FW == 1) {
            return {~0ull, ~0ull};
        } else {
            if (nh > 128)
                return {~0ull, ~0ull};
            unsigned long long words[4];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int i = lane + 32 * b;
                bool above_cutoff = false;
                if (i < nh) {
                    const float cutoff = SKIP_TAU * air[i];
                    above_cutoff = density[i] > cutoff || (extra && extra[i] > cutoff);
                }
                words[b] = __ballot_sync(0xffffffffu, above_cutoff);
            }
            return {words[0] | (words[1] << 32), words[2] | (words[3] << 32)};
        }
    }
};

struct ProfileParams {
    float height;
    const float *aer2;
    const float *table;
    int mask;
    float air_surface;
    float st_center = 0.f, st_sigma = 1.f, st_norm = 1.f;
#ifdef LAYERED_AIR
    float layer_air = 0.f, layer_absorption = -1.f;
#endif
};

struct ExtinctionParams {
    ProfileParams profile;
    const float *ext;
    const float *st_ext = nullptr;
};

// Evaluate the five separable component profiles (air, tropo_aerosol, O3, NO2, O4) and strato.
__device__ __forceinline__ void profile_at(float h, const ProfileParams &profile, float *prof,
                                           float &st_prof) {
    const bool ext_lower = outside_support(h, false);
    const bool ext_air = outside_support(h, true);
    float x = profile_coordinate(h);
    int idx = min((int)x, PROFILE_LAST);
    float frac = x - (float)idx;
    if (ext_air) {
        prof[0] = 0.f;
#ifdef LAYERED_AIR
    } else if (true) {
        prof[0] = profile.layer_air;
        // Shell absorption shares geometric support with air; extinction reads slot 2.
        if (profile.layer_absorption >= 0.f) {
            prof[1] = prof[3] = prof[4] = st_prof = 0.f;
            prof[2] = profile.layer_absorption;
            return;
        }
#endif
    } else if (profile.mask & 1) {
        float t0 = profile.table[idx * 3];
        prof[0] = t0 + frac * (profile.table[(idx + 1) * 3] - t0);
    } else {
        prof[0] = expf(-h / 8.f);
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
        prof[1] = expf(-h / profile.height);
    if (profile.mask & 2) {
        float t1 = profile.table[idx * 3 + 1];
        prof[2] = t1 + frac * (profile.table[(idx + 1) * 3 + 1] - t1);
    } else {
        prof[2] = fmaxf(0.f, 1.f - fabsf(h - 25.f) / 15.f);
    }
    {
        float t2 = profile.table[idx * 3 + 2];
        prof[3] = t2 + frac * (profile.table[(idx + 1) * 3 + 2] - t2);
    }
    float q = prof[0] / profile.air_surface;
    prof[4] = q * q;
    if constexpr (ProfilePolicy::strato) {
        float st_t = (h - profile.st_center) / profile.st_sigma;
        st_prof = expf(-.5f * (st_t * st_t)) / profile.st_norm;
    } else {
        st_prof = 0.f;
    }
}

// Total extinction coefficient for wavelength w.
__device__ __forceinline__ float extinction_at(const float *prof, float st_prof,
                                               const ExtinctionParams &optics, int w) {
    float b = 0.f;
#pragma unroll
    for (int k = 0; k < NCOMP; k++)
        b += prof[k] * optics.ext[k * FW + w];
    if constexpr (ProfilePolicy::strato)
        b += st_prof * optics.st_ext[w];
    return b;
}
