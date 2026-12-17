// ---- Quadrature nodes and corner SH contraction ----
// Start with geometry.cu for point evaluation and samples.cu for the SH basis.
// A corner is a source grid cell. The warp contracts its coefficients by azimuthal order m.
// Compare cache reuse and source evaluation with reuse_corners and _transport in numpy_reference.py.

#ifndef LUT_ONLY

// Each lane owns one cached GL node when the quadrature fits in a warp.
struct NodeWeights {
    float u, w;
};
__device__ __forceinline__ NodeWeights quadrature_node(int node, int nq, bool active,
                                                       const float *gu, const float *gw,
                                                       float cached_u, float cached_w) {
    if (nq <= 32)
        return {__shfl_sync(0xffffffffu, cached_u, node), __shfl_sync(0xffffffffu, cached_w, node)};
    return active ? NodeWeights{gu[node], gw[node]} : NodeWeights{};
}

// Dispatch depends on the record type, without conditional argument lists.
template <class Record>
__device__ __forceinline__ void
evaluate_point(Record &s, const float *p, const float *d, const float *B, const float *dl, float st,
               const PathSegment &path, float u, float w, const float *h, int nh,
               const float *chi, int nc, const ProfileParams &profile, const float *sun_h, int nsh,
               const float *sun_col, int nsx, bool first, const float *st_sun_col = nullptr) {
    if constexpr (TransportPolicy::slim_rays && TransportPolicy::batched_points)
        point_m2(s, p, d, B, dl, path, u, w, h, nh, chi, nc);
    else
        point(s, p, d, B, dl, st, path, u, w, h, nh, chi, nc, profile, sun_h, nsh, sun_col,
              nsx, first, st_sun_col);
}

__device__ __forceinline__ float2 warm_sh_pair(const float *ptr, int64_t cell, int w, int k) {
    const int64_t i = (cell * ((FW + 1) / 2) + w / 2) * KPAD + k;
    return ((const float2 *)ptr)[i];
}

// Fill one corner's Fourier coefficients. Each lane owns m=lane; lane 0 also
// owns m=32. Layer masks are warp uniform and never change the summation order.
template <class Record>
__device__ __forceinline__ void
contract_corner(Record &s, float (&cache)[4][TW], float (&scache)[4][TW], int (&tags)[4],
                const float *y, const float *src_sh, int lane, int corner, int cc, int cells,
                bool live_a, bool live_s) {
    const bool aerosol_live = live_a || (TransportPolicy::combined_sh && live_s);
#pragma unroll
    for (int w = 0; w < TW; ++w)
        cache[corner][w] = 0.f;
    if constexpr (TransportPolicy::strato)
        for (int w = 0; w < TW; ++w)
            scache[corner][w] = 0.f;
    for (int l = 0; l <= SH_L; ++l) {
        if (lane <= l) {
            int k = ix(l, lane);
            float pref = y[k];
            if (aerosol_live) {
#pragma unroll
                for (int w = 0; w < TW; w += 2) {
                    float2 pair = warm_sh_pair(src_sh, cc, w, k);
                    cache[corner][w] += pref * pair.x;
                    if (w + 1 < TW)
                        cache[corner][w + 1] += pref * pair.y;
                }
            }
            if constexpr (TransportPolicy::strato && !TransportPolicy::combined_sh) {
                if (live_s) {
#pragma unroll
                    for (int w = 0; w < TW; w += 2) {
                        float2 pair = warm_sh_pair(src_sh, cells + cc, w, k);
                        scache[corner][w] += pref * pair.x;
                        if (w + 1 < TW)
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
                for (int w = 0; w < TW; w += 2) {
                    float2 pair = warm_sh_pair(src_sh, cc, w, 560);
                    float v = 0.f;
                    v += y[560] * pair.x;
                    s.c32[corner][w] = v;
                    if (w + 1 < TW) {
                        float v1 = 0.f;
                        v1 += y[560] * pair.y;
                        s.c32[corner][w + 1] = v1;
                    }
                }
            }
            if constexpr (TransportPolicy::strato) {
                if constexpr (TransportPolicy::combined_sh) {
                    for (int w = 0; w < TW; ++w)
                        s.st_c32[corner][w] = 0.f;
                } else if (live_s) {
#pragma unroll
                    for (int w = 0; w < TW; w += 2) {
                        float2 pair = warm_sh_pair(src_sh, cells + cc, w, 560);
                        float v = 0.f;
                        v += y[560] * pair.x;
                        s.st_c32[corner][w] = v;
                        if (w + 1 < TW) {
                            float v1 = 0.f;
                            v1 += y[560] * pair.y;
                            s.st_c32[corner][w + 1] = v1;
                        }
                    }
                }
            }
        } else {
            for (int w = 0; w < TW; ++w)
                s.c32[corner][w] = 0.f;
            if constexpr (TransportPolicy::strato)
                for (int w = 0; w < TW; ++w)
                    s.st_c32[corner][w] = 0.f;
        }
    }
    tags[corner] = cc;
}

// Wavelength-contiguous SH contraction: half-warp 0 owns m0=2p, half-warp 1 owns m1=2p+1,
// lanes 0..14 / 16..30 own wavelengths 0..14 (exact 128-byte coalesced L1 line for k and k+1).
__device__ __forceinline__ void
contract_corner_paired(float (&cache)[4][TW], float *c32_row, int (&tags)[4],
                    const float *y, const float *src_sh, int lane, int corner, int cc) {
    const int hw = lane >> 4;
    const int w = lane & 15;
    const bool w_ok = w < TW;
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
        for (int wi = 0; wi < TW; ++wi) {
            const float v0 = __shfl_sync(0xffffffffu, acc, wi);
            const float v1 = __shfl_sync(0xffffffffu, acc, 16 + wi);
            if constexpr (SH_L == 32) {
                if (m0 == 32) {
                    if (lane == 0)
                        c32_row[corner * TW + wi] = v0;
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

// Every lane participates in the same shuffle tree; one lane owns each wavelength.
__device__ __forceinline__ float reduce_scatter_corner_ptr(const float (&cache)[4][TW],
                                                           const float *c32_corner, const float *cm,
                                                           int corner, int lane) {
    const float cml = lane <= SH_L ? cm[lane] : 0.f;
    float r[8];
    const bool u16 = (lane & 16) != 0;
    _Pragma("unroll") for (int V = 0; V < 8; V++) {
        float xa = 0.f, xb = 0.f;
        if (V < TW) {
            xa = cml * cache[corner][V];
            if constexpr (SH_L == 32) {
                if (lane == 0)
                    xa += cm[32] * c32_corner[V];
            }
        }
        if (V + 8 < TW) {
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

__device__ __forceinline__ float reduce_scatter_corner(const float (&cache)[4][TW],
                                                       const float (&c32)[4][TW], const float *cm,
                                                       int corner, int lane) {
    return reduce_scatter_corner_ptr(cache, c32[corner], cm, corner, lane);
}

// Fixed bank indexes keep Fourier cache rows eligible for register promotion.
// All lanes call; only lane 0 copies the shared m=32 term.
template <int Dst, int Src, class Record>
__device__ __forceinline__ void reuse_corner(Record &s, float (&cache)[4][TW],
                                             float (&scache)[4][TW], int (&tags)[4], int lane) {
#pragma unroll
    for (int w = 0; w < TW; ++w)
        cache[Dst][w] = cache[Src][w];
    if (lane == 0) {
#pragma unroll
        for (int w = 0; w < TW; ++w)
            s.c32[Dst][w] = s.c32[Src][w];
    }
    if constexpr (TransportPolicy::strato) {
#pragma unroll
        for (int w = 0; w < TW; ++w)
            scache[Dst][w] = scache[Src][w];
        if (lane == 0) {
#pragma unroll
            for (int w = 0; w < TW; ++w)
                s.st_c32[Dst][w] = s.st_c32[Src][w];
        }
    }
    tags[Dst] = s.cell[Dst];
}
#endif // !LUT_ONLY
