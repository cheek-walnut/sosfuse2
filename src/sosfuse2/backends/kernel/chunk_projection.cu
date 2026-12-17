// ---- Chunk projection ----
// Start with projection.cu for the radiance layout and samples.cu for ProjectionSum.
// The host launches sos_slim_proj after the split or fast consumer writes the chunk.
// Compare the projection with _project in numpy_reference.py.

#ifndef LUT_ONLY

#if (defined(SINV) && SLIM_ON && !K_FIRST && K_PHASE == 0 && defined(ACC_IN_GLOBAL) &&              \
     !defined(SLIM_RAYS) && !defined(SLIM_RAYDUMP)) ||                                              \
    defined(FAST_VPROD_ON)
// A 64-moment x wavelength register tile over 32 contiguous rays. Each thread owns half
// the wavelengths of one moment and reuses y*cd across them. The producer's ray sort is
// irrelevant to storage (ray_rads and yb are indexed by original ray); projection uses
// original ray order, FP32 batch partials, and compensated accumulation across batches and parts.
#ifdef SPLIT_ACTIVE
#define SP_PARTS SPLIT_S
#else
#define SP_PARTS 1
#endif
#ifdef FAST_VPROD_ON
#define SP_THREADS FAST_THREADS
#else
#define SP_THREADS 128
#endif
#define SP_MOMENTS (SP_THREADS / 2)
#define SP_RAYS 32
#define SP_WAVES ((TW + 1) / 2)
// Entry point sos_slim_proj, section 23.
//   Compiled when: LUT_ONLY undefined; [SINV defined and SLIM_ON and not K_FIRST and K_PHASE == 0
//     and ACC_IN_GLOBAL defined and SLIM_RAYS undefined and SLIM_RAYDUMP undefined] or
//     FAST_VPROD_ON defined
//   Its section uses names of sections: 1 2 3 19
extern "C" __global__ void __launch_bounds__(SP_THREADS)
    sos_slim_proj(int cells, int nw, long long ray_base, const int64_t *cell_off,
                  const float *targets, const float *dirs, const float *weights,
                  const uint32_t *edge_off, const float *yb, const float *ray_rads, float albedo,
                  float *moments, float *flux) {
    __shared__ float y[SP_RAYS][SP_MOMENTS + 1], cd[SP_RAYS][33];
    __shared__ float rad[SP_RAYS][6 * TW], wg[SP_RAYS];
    const int cell = blockIdx.x;
    if (cell >= cells)
        return;
    const int tid = threadIdx.x, mi = tid % SP_MOMENTS;
    // The ground-only caller requests just the final projection row.
    const int mb = nw == -1 ? 4 + K : (int)blockIdx.y * SP_MOMENTS;
    const int moment = mb + mi, wbase = (tid / SP_MOMENTS) * SP_WAVES, nm = (4 + K) * TW;
    const bool isM = moment < 4 + K, isF = moment == 4 + K;
    const int sk = moment - 4, m = (isM && moment >= 4) ? LM.m[sk] : 0;
    const float *target = targets + 9 * cell;
    const int64_t cb = cell_off[cell], ce = cell_off[cell + 1];
    ProjectionSum total[SP_WAVES] = {};
    for (int part = 0; part < SP_PARTS; part++) {
        const int64_t begin = cb + (ce - cb) * part / SP_PARTS,
                      end = cb + (ce - cb) * (part + 1) / SP_PARTS;
        ProjectionSum acc[SP_WAVES] = {};
        for (int64_t rb = begin; rb < end; rb += SP_RAYS) {
            const int nr = (int)min((int64_t)SP_RAYS, end - rb);
            if (tid < nr) {
                const float *d = dirs + 3 * (rb + tid);
                float st = hypotf(d[0], d[1]);
                float cp = st > 1e-12f ? (float)(d[0] / st) : 1.f;
                cp = clip(cp, -1, 1);
                cd[tid][0] = 1;
                cd[tid][1] = cp;
                for (int mm = 2; mm < 33; mm++)
                    cd[tid][mm] = (2.f * cp) * cd[tid][mm - 1] - cd[tid][mm - 2];
                float dlz = 0;
                for (int k = 0; k < 3; k++)
                    dlz += target[3 * k + 2] * d[k];
                wg[tid] = weights[rb + tid] * fmaxf(0.f, (float)dlz);
            }
            // Consecutive lanes read consecutive coefficients in each original ray row.
            for (int i = tid; i < nr * SP_MOMENTS; i += SP_THREADS) {
                const int r = i / SP_MOMENTS, k = i % SP_MOMENTS, s = mb + k - 4;
                y[r][k] = (s >= 0 && s < K) ? yb[(rb + r - ray_base) * K + s] : 0.f;
            }
            __syncthreads();
            projection_radiance<SP_THREADS>(tid, nr, rb, ray_base, ray_rads, weights, wg, rad);
            __syncthreads();
            float sum[SP_WAVES] = {};
            if (isM || isF)
                for (int r = 0; r < nr; r++) {
                    const float yc = (moment < 4 || isF) ? 1.f : y[r][mi] * cd[r][m];
#pragma unroll
                    for (int q = 0; q < SP_WAVES; q++)
                        if (wbase + q < TW)
                            sum[q] += rad[r][(isF          ? 5
                                              : moment < 4 ? moment
                                                           : 4) *
                                                 TW +
                                             wbase + q] *
                                      yc;
                }
#pragma unroll
            for (int q = 0; q < SP_WAVES; q++)
                acc[q].add(sum[q]);
            __syncthreads();
        }
#pragma unroll
        for (int q = 0; q < SP_WAVES; q++) {
            total[q].add(acc[q].sum);
            total[q].add(acc[q].error);
        }
    }
#pragma unroll
    for (int q = 0; q < SP_WAVES; q++)
        if (wbase + q < TW) {
            if (isM)
                moments[(int64_t)cell * nm + moment * TW + wbase + q] = total[q].value();
            else if (isF)
                flux[cell * FW + GW(wbase + q)] = total[q].value() * (albedo / PI);
        }
}
#endif
#endif // !LUT_ONLY
