// ---- Query owner cells and ground direction tables ----
// Start with FastTransport in sh_layout.py for the angular grid and padding.
// The host selects query owners and prepares ground tables in solve/fast_transport.py.
// Compare the underlying phase functions with hg and mie_phase in numpy_reference.py.

#ifndef LUT_ONLY

#if K_PHASE == 2 && (defined(HG_ANGLE_BINS) || defined(SH_ANGLE_BINS))
// Mark precisely the four interpolation corners used by each query node.
// Each block combines its rays locally before publishing the occupied cells.
// Entry point query_owners, section 6.
//   Compiled when: LUT_ONLY undefined; K_PHASE == 2 and [HG_ANGLE_BINS defined or SH_ANGLE_BINS
//     defined]
//   Its section uses names of sections: 1 2 4 5
extern "C" __global__ void query_owners(const int64_t *cell_off, const float *starts,
                                          const float *dirs, const uint32_t *edge_off,
                                          const PathEdge *edges, const uint16_t *lower,
                                          const RayGeometry *rays, int nq, const float *gu,
                                          int nh, const float *h, int nc, const float *chi,
                                          unsigned *owners) {
    extern __shared__ unsigned seen[];
    const int words = (nh * nc + 31) / 32;
    const int tid = threadIdx.x, lane = tid & 31, cell = blockIdx.x;
    for (int i = tid; i < words; i += blockDim.x)
        seen[i] = 0;
    __syncthreads();
    const float *p = starts + 5 * (int64_t)cell;
    for (int64_t ray = cell_off[cell] + tid / 32; ray < cell_off[cell + 1]; ray += blockDim.x / 32) {
        const uint32_t begin = edge_off[ray], end = edge_off[ray + 1];
        for (uint32_t seg = begin; seg + 1 < end; ++seg) {
            if (fabsf(edges[seg].signed_length) <= 1e-8f)
                continue;
            const PathSegment path = path_segment(p, rays[ray], edges + seg, (lower[ray] >> (seg - begin)) & 1);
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
#endif
// Tabulate the original mirrored ground quadrature for a smooth HG phase, then prefilter
// into C2 cubic B-spline control points so each sample evaluates a 4x4 stencil.
#if defined(FAST_FIRST) && defined(HG_ANGLE_BINS) && !defined(TROPO_MIE)
#define HG_TABLE_ON
constexpr int HG_NODES = HG_ANGLE_BINS + 5;
// Entry point hg_direction_table, section 6.
//   Compiled when: LUT_ONLY undefined; FAST_FIRST defined and HG_ANGLE_BINS defined and TROPO_MIE
//     undefined
//   Its section uses names of sections: 1 2 4 5
extern "C" __global__ void hg_direction_table(const int *owners, const int64_t *off,
                                             const float *dirs, const float *val, float g,
                                             float *table) {
    const int c = blockIdx.x, ti = blockIdx.y;
    constexpr int rows = FAST_THREADS / FAST_WAVE_STRIDE;
    const int pi = blockIdx.z * rows + threadIdx.x / FAST_WAVE_STRIDE, w = threadIdx.x % FAST_WAVE_STRIDE;
    if (pi >= HG_NODES)
        return;
    float st, ct, sp, cp;
    sincosf((ti - 2) * ((float)PI / HG_ANGLE_BINS), &st, &ct);
    sincosf((pi - 2) * ((float)PI / HG_ANGLE_BINS), &sp, &cp);
    const float ex = st * cp, ey = fabsf(st * sp);
    const int cell = owners[c];
    const int64_t jb = off[cell], je = off[cell + 1];
    float sum = 0.f;
    if constexpr (FAST_WAVE_STRIDE == 16) {
        const int hw_base = threadIdx.x & 16;
        const unsigned hw_mask = hw_base ? 0xffff0000u : 0x0000ffffu;
        for (int64_t j0 = jb; j0 < je; j0 += 16) {
            const int cnt = (int)min((int64_t)16, je - j0);
            float ph_j = 0.f;
            if (w < cnt) {
                const int64_t j = j0 + w;
                const float d = ct * dirs[3 * j + 2] + ex * dirs[3 * j];
                const float e = ey * dirs[3 * j + 1];
                ph_j = .5f * (hg(clip(d + e, -1.f, 1.f), g) + hg(clip(d - e, -1.f, 1.f), g));
            }
            for (int k = 0; k < cnt; ++k) {
                const float phase = __shfl_sync(hw_mask, ph_j, hw_base + k);
                if (w < FW)
                    sum = fmaf(phase, val[(j0 + k) * FW + w], sum);
            }
        }
    } else if (w < FW) {
        for (int64_t j = jb; j < je; ++j) {
            const float d = ct * dirs[3 * j + 2] + ex * dirs[3 * j];
            const float e = ey * dirs[3 * j + 1];
            const float phase = .5f * (hg(clip(d + e, -1.f, 1.f), g) + hg(clip(d - e, -1.f, 1.f), g));
            sum = fmaf(phase, val[j * FW + w], sum);
        }
    }
    if (w < FW)
        table[((c * HG_NODES + ti) * HG_NODES + pi) * FAST_WAVE_STRIDE + w] = sum;
}

// Entry point hg_bspline_prefilter, section 6.
//   Compiled when: LUT_ONLY undefined; FAST_FIRST defined and HG_ANGLE_BINS defined and TROPO_MIE
//     undefined
//   Its section uses names of sections: 1 2 4 5
extern "C" __global__ void hg_bspline_prefilter(int n_cells, float *table) {
    const int c = blockIdx.x;
    if (c >= n_cells)
        return;
    __shared__ float u[HG_NODES];
    if (threadIdx.x == 0) {
        u[0] = 0.f;
        for (int i = 1; i < HG_NODES - 1; ++i)
            u[i] = 1.f / (4.f - u[i - 1]);
    }
    __syncthreads();
    const int hw = threadIdx.x / FAST_WAVE_STRIDE, w = threadIdx.x % FAST_WAVE_STRIDE;
    const int step = blockDim.x / FAST_WAVE_STRIDE;
    float *cell = table + (int64_t)c * (HG_NODES * HG_NODES * FAST_WAVE_STRIDE);
    if (w < FW) {
        for (int ti = hw; ti < HG_NODES; ti += step) {
            float *row = cell + ti * (HG_NODES * FAST_WAVE_STRIDE) + w;
            float prev = row[0];
            for (int i = 1; i < HG_NODES - 1; ++i) {
                prev = (6.f * row[i * FAST_WAVE_STRIDE] - prev) * u[i];
                row[i * FAST_WAVE_STRIDE] = prev;
            }
            float next = row[(HG_NODES - 1) * FAST_WAVE_STRIDE];
            for (int i = HG_NODES - 2; i >= 1; --i) {
                next = row[i * FAST_WAVE_STRIDE] - u[i] * next;
                row[i * FAST_WAVE_STRIDE] = next;
            }
        }
    }
    __syncthreads();
    if (w < FW) {
        constexpr int col_stride = HG_NODES * FAST_WAVE_STRIDE;
        for (int pi = hw; pi < HG_NODES; pi += step) {
            float *col = cell + pi * FAST_WAVE_STRIDE + w;
            float prev = col[0];
            for (int i = 1; i < HG_NODES - 1; ++i) {
                prev = (6.f * col[i * col_stride] - prev) * u[i];
                col[i * col_stride] = prev;
            }
            float next = col[(HG_NODES - 1) * col_stride];
            for (int i = HG_NODES - 2; i >= 1; --i) {
                next = col[i * col_stride] - u[i] * next;
                col[i * col_stride] = next;
            }
        }
    }
}

struct HgSpline {
    int knot;
    float w[4];
    __device__ __forceinline__ explicit HgSpline(float angle) {
        knot = min(HG_ANGLE_BINS - 1, max(0, (int)angle));
        const float t = clip(angle - (float)knot, 0.f, 1.f);
        const float om = 1.f - t;
        const float t2 = t * t, t3 = t2 * t;
        w[0] = (1.f / 6.f) * (om * om * om);
        w[1] = (1.f / 6.f) * (3.f * t3 - 6.f * t2 + 4.f);
        w[2] = (1.f / 6.f) * (-3.f * t3 + 3.f * t2 + 3.f * t + 1.f);
        w[3] = (1.f / 6.f) * t3;
    }
};

__device__ __forceinline__ float ground_hg_at(const float *const *cells, const FirstPoint &pt, int w) {
    const HgSpline theta(pt.mu);
    const HgSpline phi(pt.exd);
    const int base_off = ((theta.knot + 1) * HG_NODES + (phi.knot + 1)) * FAST_WAVE_STRIDE + w;
    const int4 cells4 = *(const int4 *)pt.cell;
    const float4 swv = *(const float4 *)pt.sw;
    const int cc_arr[4] = {cells4.x, cells4.y, cells4.z, cells4.w};
    const float sw_arr[4] = {swv.x, swv.y, swv.z, swv.w};
    float sum = 0.f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float *table = cells[cc_arr[c]];
        if (table) {
            const float *row = table + base_off;
            float value = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float azimuth = 0.f;
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    azimuth = fmaf(phi.w[i], row[(j * HG_NODES + i) * FAST_WAVE_STRIDE], azimuth);
                value = fmaf(theta.w[j], azimuth, value);
            }
            sum = fmaf(sw_arr[c], value, sum);
        }
    }
    return sum;
}
#ifdef STRATO
// Tabulate mirrored tropospheric HG and stratospheric Mie ground quadratures together.
// Entry point hg_strato_direction_table, section 6.
//   Compiled when: LUT_ONLY undefined; FAST_FIRST defined and HG_ANGLE_BINS defined and TROPO_MIE
//     undefined; STRATO defined
//   Its section uses names of sections: 1 2 4 5
extern "C" __global__ void hg_strato_direction_table(const int *owners, const int64_t *off,
                                                     const float *dirs, const float *val,
                                                     const float *st_chi, float g, float2 *table) {
    const int c = blockIdx.x, ti = blockIdx.y;
    constexpr int rows = FAST_THREADS / FAST_WAVE_STRIDE;
    const int pi = blockIdx.z * rows + threadIdx.x / FAST_WAVE_STRIDE,
              w = threadIdx.x % FAST_WAVE_STRIDE;
    if (pi >= HG_NODES)
        return;
    float st, ct, sp, cp;
    sincosf((ti - 2) * ((float)PI / HG_ANGLE_BINS), &st, &ct);
    sincosf((pi - 2) * ((float)PI / HG_ANGLE_BINS), &sp, &cp);
    const float ex = st * cp, ey = fabsf(st * sp);
    const int cell = owners[c];
    const int64_t jb = off[cell], je = off[cell + 1];
    float sum_hg = 0.f, sum_st = 0.f;
    if constexpr (FAST_WAVE_STRIDE == 16) {
        const int hw_base = threadIdx.x & 16;
        const unsigned hw_mask = hw_base ? 0xffff0000u : 0x0000ffffu;
        for (int64_t j0 = jb; j0 < je; j0 += 16) {
            const int cnt = (int)min((int64_t)16, je - j0);
            float ph_hg_j = 0.f, fp_j = 0.f, fm_j = 0.f;
            int lp_j = 0, lm_j = 0;
            if (w < cnt) {
                const int64_t j = j0 + w;
                const float d = ct * dirs[3 * j + 2] + ex * dirs[3 * j];
                const float e = ey * dirs[3 * j + 1];
                const float up = clip(d + e, -1.f, 1.f), um = clip(d - e, -1.f, 1.f);
                ph_hg_j = .5f * (hg(up, g) + hg(um, g));
                const float xp = (up + 1.f) * (float)(STRATO_LUT_BINS / 2);
                const float xm = (um + 1.f) * (float)(STRATO_LUT_BINS / 2);
                lp_j = min((int)xp, STRATO_LUT_BINS - 1);
                fp_j = xp - (float)lp_j;
                lm_j = min((int)xm, STRATO_LUT_BINS - 1);
                fm_j = xm - (float)lm_j;
            }
            for (int k = 0; k < cnt; ++k) {
                const int src_lane = hw_base + k;
                const float ph_hg = __shfl_sync(hw_mask, ph_hg_j, src_lane);
                const int lp = __shfl_sync(hw_mask, lp_j, src_lane);
                const float fp = __shfl_sync(hw_mask, fp_j, src_lane);
                const int lm = __shfl_sync(hw_mask, lm_j, src_lane);
                const float fm = __shfl_sync(hw_mask, fm_j, src_lane);
                if (w < FW) {
                    const float v = val[(j0 + k) * FW + w];
                    const float ap = st_chi[(33 + lp) * FW + w], bp = st_chi[(34 + lp) * FW + w];
                    const float am = st_chi[(33 + lm) * FW + w], bm = st_chi[(34 + lm) * FW + w];
                    const float ph_st = .5f * ((ap + fp * (bp - ap)) + (am + fm * (bm - am)));
                    sum_hg = fmaf(ph_hg, v, sum_hg);
                    sum_st = fmaf(ph_st, v, sum_st);
                }
            }
        }
    } else if (w < FW) {
        for (int64_t j = jb; j < je; ++j) {
            const float d = ct * dirs[3 * j + 2] + ex * dirs[3 * j];
            const float e = ey * dirs[3 * j + 1];
            const float up = clip(d + e, -1.f, 1.f), um = clip(d - e, -1.f, 1.f);
            const float v = val[j * FW + w];
            const float ph_hg = .5f * (hg(up, g) + hg(um, g));
            const float ph_st = .5f * (mie_phase(up, w, st_chi) + mie_phase(um, w, st_chi));
            sum_hg = fmaf(ph_hg, v, sum_hg);
            sum_st = fmaf(ph_st, v, sum_st);
        }
    }
    if (w < FW)
        table[((c * HG_NODES + ti) * HG_NODES + pi) * FAST_WAVE_STRIDE + w] = float2{sum_hg, sum_st};
}

// Entry point hg_strato_bspline_prefilter, section 6.
//   Compiled when: LUT_ONLY undefined; FAST_FIRST defined and HG_ANGLE_BINS defined and TROPO_MIE
//     undefined; STRATO defined
//   Its section uses names of sections: 1 2 4 5
extern "C" __global__ void hg_strato_bspline_prefilter(int n_cells, float2 *table) {
    const int c = blockIdx.x;
    if (c >= n_cells)
        return;
    __shared__ float u[HG_NODES];
    if (threadIdx.x == 0) {
        u[0] = 0.f;
        for (int i = 1; i < HG_NODES - 1; ++i)
            u[i] = 1.f / (4.f - u[i - 1]);
    }
    __syncthreads();
    const int hw = threadIdx.x / FAST_WAVE_STRIDE, w = threadIdx.x % FAST_WAVE_STRIDE;
    const int step = blockDim.x / FAST_WAVE_STRIDE;
    float2 *cell = table + (int64_t)c * (HG_NODES * HG_NODES * FAST_WAVE_STRIDE);
    if (w < FW) {
        for (int ti = hw; ti < HG_NODES; ti += step) {
            float2 *row = cell + ti * (HG_NODES * FAST_WAVE_STRIDE) + w;
            float2 prev = row[0];
            for (int i = 1; i < HG_NODES - 1; ++i) {
                const float ui = u[i];
                const float2 s = row[i * FAST_WAVE_STRIDE];
                prev = float2{(6.f * s.x - prev.x) * ui, (6.f * s.y - prev.y) * ui};
                row[i * FAST_WAVE_STRIDE] = prev;
            }
            float2 next = row[(HG_NODES - 1) * FAST_WAVE_STRIDE];
            for (int i = HG_NODES - 2; i >= 1; --i) {
                const float ui = u[i];
                const float2 cur = row[i * FAST_WAVE_STRIDE];
                next = float2{cur.x - ui * next.x, cur.y - ui * next.y};
                row[i * FAST_WAVE_STRIDE] = next;
            }
        }
    }
    __syncthreads();
    if (w < FW) {
        constexpr int col_stride = HG_NODES * FAST_WAVE_STRIDE;
        for (int pi = hw; pi < HG_NODES; pi += step) {
            float2 *col = cell + pi * FAST_WAVE_STRIDE + w;
            float2 prev = col[0];
            for (int i = 1; i < HG_NODES - 1; ++i) {
                const float ui = u[i];
                const float2 s = col[i * col_stride];
                prev = float2{(6.f * s.x - prev.x) * ui, (6.f * s.y - prev.y) * ui};
                col[i * col_stride] = prev;
            }
            float2 next = col[(HG_NODES - 1) * col_stride];
            for (int i = HG_NODES - 2; i >= 1; --i) {
                const float ui = u[i];
                const float2 cur = col[i * col_stride];
                next = float2{cur.x - ui * next.x, cur.y - ui * next.y};
                col[i * col_stride] = next;
            }
        }
    }
}

__device__ __forceinline__ float2 ground_hg_strato_at(const float2 *const *cells,
                                                      const FirstPoint &pt, int w) {
    const HgSpline theta(pt.mu);
    const HgSpline phi(pt.exd);
    const int base_off = ((theta.knot + 1) * HG_NODES + (phi.knot + 1)) * FAST_WAVE_STRIDE + w;
    const int4 cells4 = *(const int4 *)pt.cell;
    const float4 swv = *(const float4 *)pt.sw;
    const int cc_arr[4] = {cells4.x, cells4.y, cells4.z, cells4.w};
    const float sw_arr[4] = {swv.x, swv.y, swv.z, swv.w};
    float2 sum = float2{0.f, 0.f};
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float2 *table = cells[cc_arr[c]];
        if (table) {
            const float2 *row = table + base_off;
            float2 value = float2{0.f, 0.f};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 azimuth = float2{0.f, 0.f};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 v = row[(j * HG_NODES + i) * FAST_WAVE_STRIDE];
                    azimuth.x = fmaf(phi.w[i], v.x, azimuth.x);
                    azimuth.y = fmaf(phi.w[i], v.y, azimuth.y);
                }
                value.x = fmaf(theta.w[j], azimuth.x, value.x);
                value.y = fmaf(theta.w[j], azimuth.y, value.y);
            }
            sum.x = fmaf(sw_arr[c], value.x, sum.x);
            sum.y = fmaf(sw_arr[c], value.y, sum.y);
        }
    }
    return sum;
}
#endif
#endif
#endif // !LUT_ONLY
