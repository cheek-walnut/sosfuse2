#pragma once

// Spherical-harmonic basis evaluation, compensated projection sums, and corner contractions.
// Compare with backends/numpy_harmonics.py and backends/numpy_reference.py (_project).

#include "config.cuh"
#include "profiles.cuh"

// Degree/order lookup table for triangular SH indices k = l*(l+1)/2 + m.
struct LMTable {
    unsigned char l[K], m[K];
    __device__ constexpr LMTable() : l(), m() {
        int k = 0;
        for (int a = 0; a <= SH_L; a++)
            for (int b = 0; b <= a; b++) {
                l[k] = (unsigned char)a;
                m[k] = (unsigned char)b;
                k++;
            }
    }
};
__constant__ LMTable LM = LMTable();

// Neumaier compensated summation preserves small terms when a new term dominates the partial.
struct ProjectionSum {
    float sum, error;
    __device__ void add(float v) {
        const float next = sum + v;
        error += fabsf(sum) >= fabsf(v) ? (sum - next) + v : (v - next) + sum;
        sum = next;
    }
    __device__ float value() const { return sum + error; }
};

// Generate one harmonic order m from its diagonal.
// Contiguous=false writes a triangular row (fl_project / sh_basis);
// Contiguous=true writes contiguous degrees for order m (sh_project).
// Fused=true keeps explicit FMAs in tiled projectors even under --fmad=false.
template <bool Contiguous, bool Fused>
__device__ __forceinline__ void
projection_column(float *out, int m, float mu, float z0, float scale, float root,
                  const float *aa, const float *bb) {
    out[Contiguous ? 0 : ix(m, m)] = scale * z0;
    if (m == SH_L)
        return;
    float z1 = (root * mu) * z0;
    out[Contiguous ? 1 : ix(m + 1, m)] = scale * z1;
    for (int l = m + 2; l <= SH_L; ++l) {
        const int k = ix(l, m);
        const float z2 = Fused ? fmaf(aa[k] * mu, z1, -(bb[k] * z0))
                               : (aa[k] * mu) * z1 - bb[k] * z0;
        out[Contiguous ? l - m : k] = scale * z2;
        z0 = z1;
        z1 = z2;
    }
}

template <bool Fused = false>
__device__ __forceinline__ void
sh_basis(float mu, float st, int lane, float *y, const float *aa, const float *bb, const float *dd) {
    mu = clip(mu, -1.f, 1.f);
    for (int m = lane; m <= SH_L; m += 32) {
        float diag = Fused ? 0.28209479177387814f : 1 / sqrtf(4 * PI);
        for (int j = 1; j <= m; ++j)
            diag = (diag * dd[j]) * st;
        const float scale = m ? (Fused ? 1.4142135623730951f : sqrtf(2.f)) : 1.f;
        const float root = m < SH_L ? sqrtf(Fused ? fmaf(2.f, (float)m, 3.f) : 2.f * m + 3) : 0.f;
        projection_column<false, Fused>(y, m, mu, diag, scale, root, aa, bb);
    }
}

__device__ __forceinline__ float projection_azimuth(float x, float st) {
    return st > 1e-12f ? clip(x / st, -1.f, 1.f) : 1.f;
}

template <bool Fused = false>
__device__ __forceinline__ void projection_cosines(float *out, float x, float st) {
    const float cp = projection_azimuth(x, st);
    out[0] = 1.f;
    out[1] = cp;
    for (int m = 2; m <= SH_L; ++m)
        out[m] = Fused ? fmaf(2.f * cp, out[m - 1], -out[m - 2])
                       : (2.f * cp) * out[m - 1] - out[m - 2];
}

template <bool Fused = false>
__device__ __forceinline__ float ground_weight(const float *target, const float *d, float weight) {
    float up = 0.f;
    for (int k = 0; k < 3; ++k)
        up = Fused ? fmaf(target[3 * k + 2], d[k], up) : up + target[3 * k + 2] * d[k];
    return weight * fmaxf(0.f, up);
}

// One wavelength of a ray; Published=true bypasses local L1 for cross-block visibility.
template <bool Published> struct ProjectionRay {
    const float *components;

    __device__ __forceinline__ float read(int k) const {
        if constexpr (Published)
            return __ldcg(components + k);
        return components[k];
    }
    __device__ __forceinline__ float trace() const { return (read(0) + read(1)) + read(2); }

    __device__ __forceinline__ float
    moment(int row, float weight, const float *basis, const float *cosines) const {
        if (row < 4)
            return read(row) * weight;
        const int mode = row - 4;
        return (trace() * weight) * (basis[mode] * cosines[LM.m[mode]]);
    }
};

// Paired SH plane accessor: adjacent wavelengths packed in float2 with KPAD mode stride.
__device__ __forceinline__ float2 warm_sh_pair(const float *ptr, int64_t cell, int w, int k) {
    const int64_t i = (cell * ((FW + 1) / 2) + w / 2) * KPAD + k;
    return ((const float2 *)ptr)[i];
}

#ifdef SH_COMBINE
static constexpr bool SH_COMBINED_PLANE = true;
#else
static constexpr bool SH_COMBINED_PLANE = false;
#endif

// Contract one source cell corner into per-lane azimuthal Fourier coefficients (lane owns m=lane;
// lane 0 also owns m=32 when SH_L==32).
template <class Record>
__device__ __forceinline__ void
contract_corner(Record &s, float (&cache)[4][FW], float (&scache)[4][FW], int (&tags)[4],
                const float *y, const float *src_sh, int lane, int corner, int cc, int cells,
                bool live_a, bool live_s) {
    const bool aerosol_live = live_a || (SH_COMBINED_PLANE && live_s);
#pragma unroll
    for (int w = 0; w < FW; ++w)
        cache[corner][w] = 0.f;
    if constexpr (ProfilePolicy::strato)
        for (int w = 0; w < FW; ++w)
            scache[corner][w] = 0.f;
    for (int l = 0; l <= SH_L; ++l) {
        if (lane <= l) {
            const int k = ix(l, lane);
            const float pref = y[k];
            if (aerosol_live) {
#pragma unroll
                for (int w = 0; w < FW; w += 2) {
                    const float2 pair = warm_sh_pair(src_sh, cc, w, k);
                    cache[corner][w] += pref * pair.x;
                    if (w + 1 < FW)
                        cache[corner][w + 1] += pref * pair.y;
                }
            }
            if constexpr (ProfilePolicy::strato && !SH_COMBINED_PLANE) {
                if (live_s) {
#pragma unroll
                    for (int w = 0; w < FW; w += 2) {
                        const float2 pair = warm_sh_pair(src_sh, cells + cc, w, k);
                        scache[corner][w] += pref * pair.x;
                        if (w + 1 < FW)
                            scache[corner][w + 1] += pref * pair.y;
                    }
                }
            }
        }
    }
    if (lane == 0) {
        if constexpr (SH_L == 32) {
            if (aerosol_live) {
#pragma unroll
                for (int w = 0; w < FW; w += 2) {
                    const float2 pair = warm_sh_pair(src_sh, cc, w, 560);
                    float v = 0.f;
                    v += y[560] * pair.x;
                    s.c32[corner][w] = v;
                    if (w + 1 < FW) {
                        float v1 = 0.f;
                        v1 += y[560] * pair.y;
                        s.c32[corner][w + 1] = v1;
                    }
                }
            }
            if constexpr (ProfilePolicy::strato) {
                if constexpr (SH_COMBINED_PLANE) {
                    for (int w = 0; w < FW; ++w)
                        s.st_c32[corner][w] = 0.f;
                } else if (live_s) {
#pragma unroll
                    for (int w = 0; w < FW; w += 2) {
                        const float2 pair = warm_sh_pair(src_sh, cells + cc, w, 560);
                        float v = 0.f;
                        v += y[560] * pair.x;
                        s.st_c32[corner][w] = v;
                        if (w + 1 < FW) {
                            float v1 = 0.f;
                            v1 += y[560] * pair.y;
                            s.st_c32[corner][w + 1] = v1;
                        }
                    }
                }
            }
        } else {
            for (int w = 0; w < FW; ++w)
                s.c32[corner][w] = 0.f;
            if constexpr (ProfilePolicy::strato)
                for (int w = 0; w < FW; ++w)
                    s.st_c32[corner][w] = 0.f;
        }
    }
    tags[corner] = cc;
}

// Wavelength-contiguous SH contraction: half-warp 0 owns m0=2p, half-warp 1 owns m1=2p+1,
// lanes 0..14 / 16..30 own wavelengths 0..14 (coalesced 128 B L1 lines).
__device__ __forceinline__ void
contract_corner_paired(float (&cache)[4][FW], float *c32_row, int (&tags)[4],
                       const float *y, const float *src_sh, int lane, int corner, int cc) {
    const int hw = lane >> 4;
    const int w = lane & 15;
    const bool w_ok = w < FW;
    const float *base = src_sh + (int64_t)cc * (K * FAST_WAVE_STRIDE);
#pragma unroll 1
    for (int m0 = 0; m0 <= SH_L; m0 += 2) {
        const int m1 = m0 + 1;
        const int my_m = hw ? m1 : m0;
        float acc = 0.f;
        for (int l = m0; l <= SH_L; ++l) {
            if (my_m <= l && w_ok) {
                const int k = ix(l, my_m);
                acc += y[k] * base[(int64_t)k * FAST_WAVE_STRIDE + w];
            }
        }
#pragma unroll
        for (int wi = 0; wi < FW; ++wi) {
            const float v0 = __shfl_sync(0xffffffffu, acc, wi);
            const float v1 = __shfl_sync(0xffffffffu, acc, 16 + wi);
            if constexpr (SH_L == 32) {
                if (m0 == 32) {
                    if (lane == 0)
                        c32_row[corner * FW + wi] = v0;
                } else {
                    if (lane == m0)
                        cache[corner][wi] = v0;
                    if (lane == m1)
                        cache[corner][wi] = v1;
                }
            } else {
                if (lane == m0)
                    cache[corner][wi] = v0;
                if (m1 <= SH_L && lane == m1)
                    cache[corner][wi] = v1;
            }
        }
    }
    tags[corner] = cc;
}

// Warp reduce-scatter over azimuthal order m: lane w receives wavelength w's Fourier sum.
__device__ __forceinline__ float reduce_scatter_corner_ptr(const float (&cache)[4][FW],
                                                           const float *c32_corner, const float *cm,
                                                           int corner, int lane) {
    const float cml = lane <= SH_L ? cm[lane] : 0.f;
    float r[8];
    const bool u16 = (lane & 16) != 0;
    _Pragma("unroll") for (int V = 0; V < 8; V++) {
        float xa = 0.f, xb = 0.f;
        if (V < FW) {
            xa = cml * cache[corner][V];
            if constexpr (SH_L == 32) {
                if (lane == 0)
                    xa += cm[32] * c32_corner[V];
            }
        }
        if (V + 8 < FW) {
            xb = cml * cache[corner][V + 8];
            if constexpr (SH_L == 32) {
                if (lane == 0)
                    xb += cm[32] * c32_corner[V + 8];
            }
        }
        const float send = u16 ? xa : xb, keep = u16 ? xb : xa;
        r[V] = keep + __shfl_xor_sync(0xffffffff, send, 16);
    }
    _Pragma("unroll") for (int st = 4; st; st >>= 1) {
        const bool up = (lane & (2 * st)) != 0;
        _Pragma("unroll") for (int V = 0; V < st; V++) {
            const float send = up ? r[V] : r[V + st], keep = up ? r[V + st] : r[V];
            r[V] = keep + __shfl_xor_sync(0xffffffff, send, 2 * st);
        }
    }
    const float fin = r[0] + __shfl_xor_sync(0xffffffff, r[0], 1);
    return __shfl_sync(0xffffffff, fin, (2 * lane) & 31);
}

__device__ __forceinline__ float reduce_scatter_corner(const float (&cache)[4][FW],
                                                       const float (&c32)[4][FW], const float *cm,
                                                       int corner, int lane) {
    return reduce_scatter_corner_ptr(cache, c32[corner], cm, corner, lane);
}

__device__ __forceinline__ float reduce_corner_wave(const float *cm, float cached,
                                                    const float &order32, int lane) {
    float value = cm[lane] * cached;
    if (lane == 0)
        value += cm[32] * order32;
    for (int stride = 16; stride; stride >>= 1)
        value += __shfl_down_sync(0xffffffffu, value, stride);
    return __shfl_sync(0xffffffffu, value, 0);
}

// Copy a cached corner row into a neighboring slot while keeping register-promotable indices.
template <int Dst, int Src, class Record>
__device__ __forceinline__ void reuse_corner(Record &s, float (&cache)[4][FW],
                                             float (&scache)[4][FW], int (&tags)[4], int lane) {
#pragma unroll
    for (int w = 0; w < FW; ++w)
        cache[Dst][w] = cache[Src][w];
    if (lane == 0) {
#pragma unroll
        for (int w = 0; w < FW; ++w)
            s.c32[Dst][w] = s.c32[Src][w];
    }
    if constexpr (ProfilePolicy::strato) {
#pragma unroll
        for (int w = 0; w < FW; ++w)
            scache[Dst][w] = scache[Src][w];
        if (lane == 0) {
#pragma unroll
            for (int w = 0; w < FW; ++w)
                s.st_c32[Dst][w] = s.st_c32[Src][w];
        }
    }
    tags[Dst] = s.cell[Dst];
}
