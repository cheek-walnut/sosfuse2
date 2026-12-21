// ---- Query owner cells and ground direction tables ----
// Start with FastTransport in sh_layout.py for the angular grid and padding.
// The host selects query owners and prepares ground tables in solve/fast_transport.py.
// Compare the underlying phase functions with hg and mie_phase in numpy_reference.py.

#ifndef LUT_ONLY

#if K_PHASE == 2 && (defined(HG_ANGLE_BINS) || defined(SH_ANGLE_BINS))
// Mark precisely the four interpolation corners used by each query node.
// Each block combines its rays locally before publishing the occupied cells.
// Entry point query_owners, section 7.
//   Compiled when: LUT_ONLY undefined; K_PHASE == 2 and [HG_ANGLE_BINS defined or SH_ANGLE_BINS
//     defined]
//   Its section uses names of sections: 1 2 4 6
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

// One half warp works on one direction for FW15. Each lane prepares the
// phase for a different ground ray, then broadcasts it to all wavelengths.
// FW1 uses a single direction at a time and needs no cross-lane exchange.
struct HgPhase {
    float tropo;
    PhaseKnot plus, minus;

    template <bool WithStrato>
    __device__ __forceinline__ void prepare(float up, float um, float g) {
        tropo = .5f * (hg(up, g) + hg(um, g));
        if constexpr (WithStrato) {
            plus = PhaseKnot::locate(up, STRATO_LUT_BINS);
            minus = PhaseKnot::locate(um, STRATO_LUT_BINS);
        }
    }

    template <bool WithStrato>
    __device__ __forceinline__ HgPhase broadcast(int slot) const {
        const int base = threadIdx.x & 16;
        const unsigned mask = base ? 0xffff0000u : 0x0000ffffu;
        const int src = base + slot;
        HgPhase phase{};
        phase.tropo = __shfl_sync(mask, tropo, src);
        if constexpr (WithStrato) {
            phase.plus.index = __shfl_sync(mask, plus.index, src);
            phase.plus.fraction = __shfl_sync(mask, plus.fraction, src);
            phase.minus.index = __shfl_sync(mask, minus.index, src);
            phase.minus.fraction = __shfl_sync(mask, minus.fraction, src);
        }
        return phase;
    }
};

template <bool WithStrato, class Value>
__device__ __forceinline__ void build_hg_table(const int *owners, const int64_t *off,
                                              const float *dirs, const float *val,
                                              const float *st_chi, float g, Value *table) {
    const int c = blockIdx.x, ti = blockIdx.y;
    constexpr int rows = FAST_THREADS / FAST_WAVE_STRIDE;
    const int pi = blockIdx.z * rows + threadIdx.x / FAST_WAVE_STRIDE;
    const int w = threadIdx.x % FAST_WAVE_STRIDE;
    if (pi >= HG_NODES)
        return;
    float st, ct, sp, cp;
    sincosf((ti - 2) * ((float)PI / HG_ANGLE_BINS), &st, &ct);
    sincosf((pi - 2) * ((float)PI / HG_ANGLE_BINS), &sp, &cp);
    const float ex = st * cp, ey = fabsf(st * sp);
    const int cell = owners[c];
    const int64_t end = off[cell + 1];
    constexpr int batch = FAST_WAVE_STRIDE == 16 ? 16 : 1;
    float2 sum{};
    for (int64_t j0 = off[cell]; j0 < end; j0 += batch) {
        const int count = (int)min((int64_t)batch, end - j0);
        HgPhase local{};
        if (w < count) {
            const float *d = dirs + 3 * (j0 + w);
            const float a = ct * d[2] + ex * d[0], b = ey * d[1];
            local.prepare<WithStrato>(clip(a + b, -1.f, 1.f), clip(a - b, -1.f, 1.f), g);
        }
        for (int k = 0; k < count; ++k) {
            HgPhase phase = local;
            if constexpr (batch > 1)
                phase = local.broadcast<WithStrato>(k);
            if (w < FW) {
                const float v = val[(j0 + k) * FW + w];
                sum.x = fmaf(phase.tropo, v, sum.x);
                if constexpr (WithStrato) {
                    const float *lut = st_chi + 33 * FW;
                    const float mie = .5f * (phase.plus.read(lut, w) + phase.minus.read(lut, w));
                    sum.y = fmaf(mie, v, sum.y);
                }
            }
        }
    }
    if (w < FW) {
        const int index = ((c * HG_NODES + ti) * HG_NODES + pi) * FAST_WAVE_STRIDE + w;
        if constexpr (WithStrato)
            table[index] = sum;
        else
            table[index] = sum.x;
    }
}

// The two tables use identical spline operations, independently for each
// component. The prefilter follows --fmad. Interpolation always fuses.
__device__ __forceinline__ float hg_forward(float sample, float prev, float u) {
    return (6.f * sample - prev) * u;
}
__device__ __forceinline__ float2 hg_forward(float2 sample, float2 prev, float u) {
    return {hg_forward(sample.x, prev.x, u), hg_forward(sample.y, prev.y, u)};
}
__device__ __forceinline__ float hg_backward(float sample, float next, float u) {
    return sample - u * next;
}
__device__ __forceinline__ float2 hg_backward(float2 sample, float2 next, float u) {
    return {hg_backward(sample.x, next.x, u), hg_backward(sample.y, next.y, u)};
}
__device__ __forceinline__ float hg_add(float w, float v, float sum) {
    return fmaf(w, v, sum);
}
__device__ __forceinline__ float2 hg_add(float w, float2 v, float2 sum) {
    return {fmaf(w, v.x, sum.x), fmaf(w, v.y, sum.y)};
}

// Tridiagonal solve along one axis. The two endpoints stay fixed.
template <int Stride, class Value>
__device__ __forceinline__ void hg_filter_line(Value *line, const float *u) {
    Value prev = line[0];
    for (int i = 1; i < HG_NODES - 1; ++i) {
        prev = hg_forward(line[i * Stride], prev, u[i]);
        line[i * Stride] = prev;
    }
    Value next = line[(HG_NODES - 1) * Stride];
    for (int i = HG_NODES - 2; i >= 1; --i) {
        next = hg_backward(line[i * Stride], next, u[i]);
        line[i * Stride] = next;
    }
}

template <class Value>
__device__ __forceinline__ void hg_prefilter(int n_cells, Value *table) {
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
    constexpr int pitch = HG_NODES * FAST_WAVE_STRIDE;
    const int line = threadIdx.x / FAST_WAVE_STRIDE, w = threadIdx.x % FAST_WAVE_STRIDE;
    const int step = blockDim.x / FAST_WAVE_STRIDE;
    Value *cell = table + (int64_t)c * HG_NODES * pitch + w;
    if (w < FW)
        for (int i = line; i < HG_NODES; i += step)
            hg_filter_line<FAST_WAVE_STRIDE>(cell + i * pitch, u);
    __syncthreads();  // every row must be ready before any column is read
    if (w < FW)
        for (int i = line; i < HG_NODES; i += step)
            hg_filter_line<pitch>(cell + i * FAST_WAVE_STRIDE, u);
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

template <class Value>
__device__ __forceinline__ Value ground_hg_at(const Value *const *cells, const FirstPoint &pt, int w) {
    const HgSpline theta(pt.mu), phi(pt.exd);
    const int start = ((theta.knot + 1) * HG_NODES + phi.knot + 1) * FAST_WAVE_STRIDE + w;
    const int4 ids = *reinterpret_cast<const int4 *>(pt.cell);
    const float4 weights = *reinterpret_cast<const float4 *>(pt.sw);
    const int corner[4] = {ids.x, ids.y, ids.z, ids.w};
    const float sw[4] = {weights.x, weights.y, weights.z, weights.w};
    Value sum{};
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const Value *table = cells[corner[c]];
        if (!table)
            continue;
        Value value{};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            Value azimuth{};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const Value sample = table[start + (j * HG_NODES + i) * FAST_WAVE_STRIDE];
                azimuth = hg_add(phi.w[i], sample, azimuth);
            }
            value = hg_add(theta.w[j], azimuth, value);
        }
        sum = hg_add(sw[c], value, sum);
    }
    return sum;
}

// Entry point hg_direction_table, section 7.
//   Compiled when: LUT_ONLY undefined; FAST_FIRST defined and HG_ANGLE_BINS defined and TROPO_MIE
//     undefined
//   Its section uses names of sections: 1 2 4 6
extern "C" __global__ void hg_direction_table(const int *owners, const int64_t *off,
                                             const float *dirs, const float *val, float g,
                                             float *table) {
    build_hg_table<false>(owners, off, dirs, val, nullptr, g, table);
}

// Entry point hg_bspline_prefilter, section 7.
//   Compiled when: LUT_ONLY undefined; FAST_FIRST defined and HG_ANGLE_BINS defined and TROPO_MIE
//     undefined
//   Its section uses names of sections: 1 2 4 6
extern "C" __global__ void hg_bspline_prefilter(int n_cells, float *table) {
    hg_prefilter(n_cells, table);
}

#ifdef STRATO
// Entry point hg_strato_direction_table, section 7.
//   Compiled when: LUT_ONLY undefined; FAST_FIRST defined and HG_ANGLE_BINS defined and TROPO_MIE
//     undefined; STRATO defined
//   Its section uses names of sections: 1 2 4 6
extern "C" __global__ void hg_strato_direction_table(const int *owners, const int64_t *off,
                                                    const float *dirs, const float *val,
                                                    const float *st_chi, float g, float2 *table) {
    build_hg_table<true>(owners, off, dirs, val, st_chi, g, table);
}

// Entry point hg_strato_bspline_prefilter, section 7.
//   Compiled when: LUT_ONLY undefined; FAST_FIRST defined and HG_ANGLE_BINS defined and TROPO_MIE
//     undefined; STRATO defined
//   Its section uses names of sections: 1 2 4 6
extern "C" __global__ void hg_strato_bspline_prefilter(int n_cells, float2 *table) {
    hg_prefilter(n_cells, table);
}
#endif // STRATO
#endif // FAST_FIRST && HG_ANGLE_BINS && !TROPO_MIE
#endif // !LUT_ONLY
