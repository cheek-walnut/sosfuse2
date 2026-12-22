// Aerosol source producers feeding fast_warm.cu (sos_fast_slim):
//   - query_owners:       mark the source cells actually touched by a sparse query bundle
//   - sh_direction_table: synthesize per-cell (theta, phi) angular B-spline tables from SH
//   - vp_c0cp_chunk:      emit (cell0, cos_phi) point records for direct SH contraction
//   - sh_query_ray:       contract SH directly along sparse query rays (no visitor sort)
//   - sos_vprod_direct:   contract SH per source cell over sorted visitor blocks
//
// Launch host: solve/fast_transport.py.

#include "common/config.cuh"
#include "common/geometry.cuh"
#include "common/harmonics.cuh"
#include "common/panels.cuh"
#include "common/profiles.cuh"

// Direct-producer tile parameters are supplied by backends/sh_layout.py (FastTransport.defines).
#ifndef VP_PAIR_LANES
#define VP_PAIR_LANES 8
#endif
#ifndef VP_VISITOR_TILE
#define VP_VISITOR_TILE (FAST_THREADS / VP_PAIR_LANES)
#endif

__device__ __forceinline__ float sh_coefficient(const float *src, int cell, int k, int w) {
    if constexpr (K_PHASE == 2 && SH_COMBINED_PLANE) {
        const float2 pair = warm_sh_pair(src, cell, w, k);
        return (w & 1) ? pair.y : pair.x;
    }
    return src[((int64_t)cell * K + k) * FAST_WAVE_STRIDE + w];
}

// ============================================================================
// 1. Query owner bitmask
// ============================================================================

#if K_PHASE == 2 && (defined(HG_ANGLE_BINS) || defined(SH_ANGLE_BINS))
// Mark the four bilinear corners touched by every query node; each block combines locally first.
extern "C" __global__ void query_owners(const int64_t *cell_off, const float *starts,
                                        const float *dirs, const uint32_t *edge_off,
                                        const PathEdge *edges, const uint16_t *lower,
                                        const RayGeometry *rays, int nq, const float *gu, int nh,
                                        const float *h, int nc, const float *chi,
                                        unsigned *owners) {
    extern __shared__ unsigned seen[];
    const int words = (nh * nc + 31) / 32;
    const int tid = threadIdx.x, lane = tid & 31, cell = blockIdx.x;
    for (int i = tid; i < words; i += blockDim.x)
        seen[i] = 0;
    __syncthreads();
    const float *p = starts + 5 * (int64_t)cell;
    for (int64_t ray = cell_off[cell] + tid / 32; ray < cell_off[cell + 1];
         ray += blockDim.x / 32) {
        const uint32_t begin = edge_off[ray], end = edge_off[ray + 1];
        for (uint32_t seg = begin; seg + 1 < end; ++seg) {
            if (fabsf(edges[seg].signed_length) <= 1e-8f)
                continue;
            const PathSegment path =
                path_segment(p, rays[ray], edges + seg, (lower[ray] >> (seg - begin)) & 1);
            for (int q = lane; q < nq; q += 32) {
                const PathCell sample = path_cell(p, dirs + 3 * ray, path, gu[q], h, nh, chi, nc);
#pragma unroll
                for (int row = 0; row < 2; ++row) {
                    const int c = (sample.ir + row) * nc + sample.j;
                    atomicOr(seen + c / 32, 3u << (c & 31));
                    if ((c & 31) == 31)
                        atomicOr(seen + c / 32 + 1, 1u);
                }
            }
        }
    }
    __syncthreads();
    for (int i = tid; i < words; i += blockDim.x)
        if (seen[i])
            atomicOr(owners + i, seen[i]);
}
#endif // K_PHASE == 2 && (HG_ANGLE_BINS || SH_ANGLE_BINS)

// ============================================================================
// 2. Angular B-spline direction table producer
// ============================================================================

#ifdef SH_ANGLE_BINS
// Each block synthesizes two adjacent polar knots across all azimuths for one live cell,
// halving global reads of src compared to one polar knot per block.
extern "C" __global__ void sh_direction_table(const int *owners, const float *src,
                                              const float *polar, const float *azimuth,
                                              float *table) {
    constexpr int nodes = SH_ANGLE_BINS + 3;
    const int c = blockIdx.x, cell = owners[c], tp = blockIdx.y, tid = threadIdx.x;
    const int th0 = 2 * tp, th1 = th0 + 1;
    const bool has1 = th1 < nodes;
    __shared__ float amp0[SH_L + 1][FAST_WAVE_STRIDE];
    __shared__ float amp1[SH_L + 1][FAST_WAVE_STRIDE];
    for (int i = tid; i < (SH_L + 1) * FAST_WAVE_STRIDE; i += blockDim.x) {
        const int m = i / FAST_WAVE_STRIDE, w = i % FAST_WAVE_STRIDE;
        float sum0 = 0.f, sum1 = 0.f;
        for (int l = m; l <= SH_L; ++l) {
            const int k = ix(l, m);
            const float s = sh_coefficient(src, cell, k, w);
            sum0 = fmaf(s, polar[th0 * K + k], sum0);
            if (has1)
                sum1 = fmaf(s, polar[th1 * K + k], sum1);
        }
        amp0[m][w] = sum0;
        amp1[m][w] = sum1;
    }
    __syncthreads();
    float *row0 = table + ((long long)c * nodes + th0) * nodes * FAST_WAVE_STRIDE;
    float *row1 = row0 + nodes * FAST_WAVE_STRIDE;
    for (int i = tid; i < nodes * FAST_WAVE_STRIDE; i += blockDim.x) {
        const int phi = i / FAST_WAVE_STRIDE, w = i % FAST_WAVE_STRIDE;
        float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
        for (int m = 0; m <= SH_L; ++m) {
            const float az = azimuth[phi * (SH_L + 1) + m];
            sum0 = fmaf(az, amp0[m][w], sum0);
            if (has1)
                sum1 = fmaf(az, amp1[m][w], sum1);
        }
        row0[i] = sum0;
        if (has1)
            row1[i] = sum1;
    }
}
#endif // SH_ANGLE_BINS

// ============================================================================
// 3. Direct SH point records & sparse ray contraction
// ============================================================================

extern "C" __global__ void __launch_bounds__(FAST_THREADS)
    vp_c0cp_chunk(int cells, int nh, int nc, int nq, long long r0, int nray, long long base,
                  const int64_t *cell_off, const float *starts, const float *dirs,
                  const uint32_t *edge_off, const PathEdge *edges, const uint16_t *lower,
                  const RayGeometry *ray_geometry, const float *gu, const float *h,
                  const float *chi, const float *hr, const float *ha, int2 *c0cp
#ifdef STRATO
                  , const float *st_density
#endif
    ) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int q = (int)blockIdx.x * (FAST_THREADS / 32) + warp;
    if (q >= nray)
        return;
    const int64_t ray = r0 + q;
#ifndef STRATO
    const float *st_density = nullptr;
#endif
    const LayerMask live = LayerMask::from_grid(nh, lane, hr, ha, st_density);
    const int cell = warp_cell_for_ray(cell_off, cells, ray, lane);
    const float *p = starts + 5 * (int64_t)cell, *d = dirs + 3 * ray;
    const float st = hypotf(d[0], d[1]);
    const float gu_l = (lane < nq && nq <= 32) ? gu[lane] : 0.f;
    const uint32_t sb = edge_off[ray], se = edge_off[ray + 1];
    for (uint32_t seg = sb; seg + 1 < se; ++seg) {
        const float length = fabsf(edges[seg].signed_length);
        const int64_t slot0 = (int64_t)(seg - ray) * nq - base;
        if (length <= 1e-8f) {
            for (int step = lane; step < nq; step += 32)
                c0cp[slot0 + step] = make_int2(-1, 0);
            continue;
        }
        const bool low = (lower[ray] >> (seg - sb)) & 1;
        const PathSegment path = path_segment(p, ray_geometry[ray], edges + seg, low);
        for (int step0 = 0; step0 < nq; step0 += 32) {
            const int step = step0 + lane;
            if (step < nq) {
                const float u = (nq <= 32) ? gu_l : gu[step];
                const PathCell sample = path_cell(p, d, path, u, h, nh, chi, nc);
                const float sh = sample.point.h, cx = sample.point.cx, sx = sample.point.sx;
                const int ir = sample.ir, j = sample.j;
                const bool any_live =
                    !outside_support(sh, false) && (live.contains(ir) || live.contains(ir + 1));
                if (!any_live) {
                    c0cp[slot0 + step] = make_int2(-1, 0);
                } else {
                    const float cp =
                        st > 1e-12f ? clip((d[0] * cx + d[1] * sx) / st, -1.f, 1.f) : 1.f;
                    c0cp[slot0 + step] = make_int2(ir * nc + j, __float_as_int(cp));
                }
            }
        }
    }
}

// Contract only the directions sampled by a small query bundle (one block per ray corner).
extern "C" __global__ void sh_query_ray(int64_t r0, int64_t base, int nq, int nc,
                                        const uint32_t *edge_off, const float *dirs,
                                        const float *aa, const float *bb, const float *dd,
                                        const int2 *points, const float *src_sh, float *aero) {
    const int tid = threadIdx.x, corner = blockIdx.y;
    const int64_t ray = r0 + blockIdx.x;
    const float *d = dirs + 3 * ray;
    __shared__ float y[K], amplitude[SH_L + 1][FAST_WAVE_STRIDE];
    if (tid < 32)
        sh_basis(d[2], hypotf(d[0], d[1]), tid, y, aa, bb, dd);
    __syncthreads();
    const int begin = (int)(((int64_t)edge_off[ray] - ray) * nq - base);
    const int end = (int)(((int64_t)edge_off[ray + 1] - ray - 1) * nq - base);
    for (int q = begin; q < end;) {
        const int lower_cell = points[q].x;
        int next = q + 1;
        while (next < end && points[next].x == lower_cell)
            ++next;
        if (lower_cell >= 0) {
            const int cell = lower_cell + (corner / 2) * nc + (corner & 1);
            for (int i = tid; i < (SH_L + 1) * FAST_WAVE_STRIDE; i += blockDim.x) {
                const int m = i / FAST_WAVE_STRIDE, w = i % FAST_WAVE_STRIDE;
                float sum = 0.f;
                for (int l = m; l <= SH_L; ++l) {
                    const int k = ix(l, m);
                    sum += y[k] * sh_coefficient(src_sh, cell, k, w);
                }
                amplitude[m][w] = sum;
            }
            __syncthreads();
            for (int node = q + tid / FAST_WAVE_STRIDE; node < next;
                 node += blockDim.x / FAST_WAVE_STRIDE) {
                const int w = tid % FAST_WAVE_STRIDE;
                const float cp = __int_as_float(points[node].y);
                float prev = 1.f, cm = cp, sum = amplitude[0][w] + cp * amplitude[1][w];
#pragma unroll
                for (int m = 2; m <= SH_L; ++m) {
                    const float c = (2.f * cp) * cm - prev;
                    sum += c * amplitude[m][w];
                    prev = cm;
                    cm = c;
                }
                aero[((int64_t)node * 4 + corner) * AERO_W + w] = sum;
            }
            __syncthreads();
        }
        q = next;
    }
}

// ============================================================================
// 4. Visitor-sorted direct SH contraction (sos_vprod_direct)
// ============================================================================

#ifdef VP_STAGE_PLANE
__device__ __forceinline__ void vp_load_plane(float2 *plane, const float2 *source, int tid) {
    constexpr int pairs = FAST_WAVE_STRIDE / 2;
    for (int i = tid; i < K * pairs; i += blockDim.x)
        vp_copy8(plane + i, source + i);
}

__device__ __forceinline__ void vp_contract_pair(const float2 *plane, const float *y, int pair,
                                                 bool live, float (&a)[SH_L + 1][2]) {
#pragma unroll
    for (int m = 0; m <= SH_L; ++m) {
        a[m][0] = 0.f;
        a[m][1] = 0.f;
    }
    if (live) {
#pragma unroll
        for (int l = 0; l <= SH_L; ++l) {
#pragma unroll
            for (int m = 0; m <= l; ++m) {
                const int k = ix(l, m);
                const float basis = y[k];
                const float2 c = plane[k * (FAST_WAVE_STRIDE / 2) + pair];
                a[m][0] += basis * c.x;
                a[m][1] += basis * c.y;
            }
        }
    }
}

__device__ __forceinline__ void vp_record_pair(int sl, float cp, bool live,
                                               const float (&a)[SH_L + 1][2], int pair,
                                               float *aero) {
    float2 *out = (float2 *)(aero + (int64_t)sl * AERO_W + 2 * pair);
    if (!live) {
        *out = float2{0.f, 0.f};
        return;
    }
    float s0 = a[0][0], s1 = a[0][1];
    s0 += cp * a[1][0];
    s1 += cp * a[1][1];
    float cm0 = 1.f, cm1 = cp;
    const float cp2 = 2.f * cp;
#pragma unroll
    for (int m = 2; m <= SH_L; ++m) {
        const float cm2 = cp2 * cm1 - cm0;
        s0 += cm2 * a[m][0];
        s1 += cm2 * a[m][1];
        cm0 = cm1;
        cm1 = cm2;
    }
    *out = float2{s0, s1};
}

__device__ __forceinline__ void vp_publish_pairs(int begin, int end, bool live,
                                                 const int *rec_slot, const int2 *c0cp,
                                                 const float (&a)[SH_L + 1][2], int pair,
                                                 float *aero) {
    for (int rb = begin; rb < end; rb += 8) {
        const int count = min(8, end - rb);
        int slot[8], cp[8];
#pragma unroll
        for (int i = 0; i < 8; ++i)
            slot[i] = i < count ? rec_slot[rb + i] : 0;
#pragma unroll
        for (int i = 0; i < 8; ++i)
            cp[i] = (live && i < count) ? c0cp[slot[i] >> 2].y : 0;
#pragma unroll
        for (int i = 0; i < 8; ++i)
            if (i < count)
                vp_record_pair(slot[i], __int_as_float(cp[i]), live, a, pair, aero);
    }
}

extern "C" __global__ void __launch_bounds__(FAST_THREADS)
    sos_vprod_direct(const int *blk, const int *vis_rbeg, const int *vis_ray, const int *rec_slot,
                     const int2 *c0cp, const float *yb, const float *src_sh, const float *hr,
                     const float *ha, int nh, int nc, float *aero
#ifdef STRATO
                     , const float *st_density
#endif
    ) {
    extern __shared__ float2 staged_plane[];
    __shared__ float vp_y[VP_VISITOR_TILE * K];
    const int b = blockIdx.x, cell = blk[3 * b], v0 = blk[3 * b + 1], v1 = blk[3 * b + 2];
    const int tid = threadIdx.x, vl = tid / VP_PAIR_LANES, pair = tid % VP_PAIR_LANES,
              lane = tid & 31, wp = tid >> 5, nwp = (int)blockDim.x >> 5;
    constexpr int pairs = FAST_WAVE_STRIDE / 2;
    const float2 *source = (const float2 *)src_sh + (int64_t)cell * K * pairs;
    const float2 *plane = VP_STAGE_PLANE ? staged_plane : source;
    const int ir = cell / nc;
    bool live = FW == 1 || nh > 128 || ha[ir] > SKIP_TAU * hr[ir];
#ifdef STRATO
    live = live || (nh <= 128 && st_density[ir] > SKIP_TAU * hr[ir]);
#endif
    if (live) {
        if constexpr (VP_STAGE_PLANE)
            vp_load_plane(staged_plane, source, tid);
        if (v0 < v1)
            vp_fill(vp_y, yb, vis_ray, v0, min(VP_VISITOR_TILE, v1 - v0), lane, wp, nwp);
    }
    for (int tb = v0; tb < v1; tb += VP_VISITOR_TILE) {
        const int nv = min(VP_VISITOR_TILE, v1 - tb);
        if (live)
            vp_copy_wait();
        __syncthreads();
        const int v = tb + vl;
        int r0 = 0, r1 = 0;
        float a[SH_L + 1][2];
        if (vl < nv && pair < pairs) {
            r0 = vis_rbeg[v];
            r1 = vis_rbeg[v + 1];
            vp_contract_pair(plane, vp_y + vl * K, pair, live, a);
        }
        __syncthreads();
        if (live && tb + VP_VISITOR_TILE < v1)
            vp_fill(vp_y, yb, vis_ray, tb + VP_VISITOR_TILE,
                    min(VP_VISITOR_TILE, v1 - tb - VP_VISITOR_TILE), lane, wp, nwp);
        if (vl < nv && pair < pairs)
            vp_publish_pairs(r0, r1, live, rec_slot, c0cp, a, pair, aero);
    }
    if (live && v0 >= v1)
        vp_copy_wait();
}
#endif // VP_STAGE_PLANE
