// ---- Ray projection ----
// Start with ProjectionSum and sh_basis in samples.cu.
// The launch in solve/transport_launch.py supplies a range of rays and their destination cells.
// Compare moment and flux accumulation with _project in numpy_reference.py.

#ifndef LUT_ONLY

// Populate the projection tile after its direction weights are published.
// Rows 0..3 are weighted components; rows 4/5 are weighted trace/ground flux.
template <int Threads, int Rays>
__device__ __forceinline__ void
projection_radiance(int tid, int count, int64_t begin, int64_t ray_base, const float *ray_rads,
                    const float *weights, const float (&ground_weight)[Rays],
                    float (&rad)[Rays][6 * TW]) {
    for (int i = tid; i < count * TW; i += Threads) {
        const int r = i / TW, w = i % TW;
        const float4 rv = *(const float4 *)(ray_rads + (begin + r - ray_base) * 4 * TW + 4 * w);
        const float weight = weights[begin + r];
        const float trace = (rv.x + rv.y) + rv.z;
        rad[r][w] = rv.x * weight;
        rad[r][TW + w] = rv.y * weight;
        rad[r][2 * TW + w] = rv.z * weight;
        rad[r][3 * TW + w] = rv.w * weight;
        rad[r][4 * TW + w] = trace * weight;
        rad[r][5 * TW + w] = trace * ground_weight[r];
    }
}

#if (defined(FL_SPLIT_ON) && defined(LAUNCH_RAY_LIMIT)) || defined(FAST_VPROD_ON)
__device__ __forceinline__ void sh_basis_fast(float mu, float st, int lane, float *__restrict__ y,
                                              const float *__restrict__ aa,
                                              const float *__restrict__ bb,
                                              const float *__restrict__ dd) {
    mu = clip(mu, -1.f, 1.f);
    for (int m = lane; m <= SH_L; m += 32) {
        float diag = 0.28209479177387814f;
        for (int j = 1; j <= m; j++)
            diag = (diag * dd[j]) * st;
        const float mult = m ? 1.4142135623730951f : 1.f;
        float z0 = diag;
        y[ix(m, m)] = mult * z0;
        if (m < SH_L) {
            float z1 = (sqrtf(fmaf(2.f, (float)m, 3.f)) * mu) * z0;
            y[ix(m + 1, m)] = mult * z1;
            for (int l = m + 2; l <= SH_L; l++) {
                const int k = ix(l, m);
                const float z2 = fmaf(aa[k] * mu, z1, -(bb[k] * z0));
                y[k] = mult * z2;
                z0 = z1;
                z1 = z2;
            }
        }
    }
}
// Batch eight rays: every warp builds one basis row, all threads load weighted radiance,
// and each output combines the FP32 batch partials with Neumaier summation. No atomics.
#define FLP_THREADS 256
#define FLP_RAYS 8
#define FLP_WAVES ((TW + 1) / 2)
#define FLP_MOMENTS ((NMOM + 127) / 128)
// Entry point fl_project, section 19.
//   Compiled when: LUT_ONLY undefined; [FL_SPLIT_ON defined and LAUNCH_RAY_LIMIT defined] or
//     FAST_VPROD_ON defined
//   Its section uses names of sections: 1 2 3
extern "C" __global__ void __launch_bounds__(FLP_THREADS)
    fl_project(int cells, long long ray_lo, const int64_t *__restrict__ cell_off,
               const float *__restrict__ targets, const float *__restrict__ dirs,
               const float *__restrict__ weights, const float *__restrict__ aa,
               const float *__restrict__ bb, const float *__restrict__ dd,
               const float *__restrict__ ray_rads, float albedo, float *__restrict__ moments,
               float *__restrict__ flux) {
    const int cell = blockIdx.x;
    if (cell >= cells)
        return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nm = NMOM * TW;
    const int mo = tid % 128, wbase = (tid / 128) * FLP_WAVES;
    __shared__ float y[FLP_RAYS][K], cd[FLP_RAYS][33];
    __shared__ float rad[FLP_RAYS][6 * TW], wg[FLP_RAYS];
    const int64_t cb = cell_off[cell], ce = cell_off[cell + 1];
    const float *target = targets + 9 * cell;
    ProjectionSum acc[FLP_MOMENTS][FLP_WAVES] = {}, gsum{};
#pragma unroll 1
    for (int64_t rb = cb; rb < ce; rb += FLP_RAYS) {
        const int nr = (int)min((int64_t)FLP_RAYS, ce - rb);
        if (warp < nr) {
            const float *d = dirs + 3 * (rb + warp);
            const float st = sqrtf(fmaf(d[0], d[0], d[1] * d[1]));
            sh_basis_fast(d[2], st, lane, y[warp], aa, bb, dd);
            if (lane == 0) {
                float cp = st > 1e-12f ? (float)(d[0] / st) : 1.f;
                cp = clip(cp, -1, 1);
                cd[warp][0] = 1;
                cd[warp][1] = cp;
                const float cp2 = 2.f * cp;
                for (int m = 2; m <= SH_L; m++)
                    cd[warp][m] = fmaf(cp2, cd[warp][m - 1], -cd[warp][m - 2]);
                float dlz = 0;
                for (int k = 0; k < 3; k++)
                    dlz = fmaf(target[3 * k + 2], d[k], dlz);
                wg[warp] = weights[rb + warp] * fmaxf(0.f, (float)dlz);
            }
        }
        __syncthreads();
        projection_radiance<FLP_THREADS>(tid, nr, rb, ray_lo, ray_rads, weights, wg, rad);
        __syncthreads();
#pragma unroll
        for (int j = 0; j < FLP_MOMENTS; j++) {
            const int moment = mo + j * 128, sk = moment - 4;
            if (moment < NMOM) {
                float part[FLP_WAVES] = {};
                int m = 0;
                if (moment >= 4) {
                    m = LM.m[sk];
                }
                for (int r = 0; r < nr; r++) {
                    const float yc = moment < 4 ? 1.f : y[r][sk] * cd[r][m];
                    const float *rrow = rad[r] + (moment < 4 ? moment : 4) * TW + wbase;
#pragma unroll
                    for (int q = 0; q < FLP_WAVES; q++)
                        if (wbase + q < TW)
                            part[q] = fmaf(rrow[q], yc, part[q]);
                }
#pragma unroll
                for (int q = 0; q < FLP_WAVES; q++)
                    acc[j][q].add(part[q]);
            }
        }
        if (tid < TW) {
            float part = 0.f;
            for (int r = 0; r < nr; r++)
                part += rad[r][5 * TW + tid];
            gsum.add(part);
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < FLP_MOMENTS; j++)
        if (mo + j * 128 < NMOM) {
#pragma unroll
            for (int q = 0; q < FLP_WAVES; q++)
                if (wbase + q < TW)
                    moments[(int64_t)cell * nm + (mo + j * 128) * TW + wbase + q] = acc[j][q].value();
        }
    if (tid < TW)
        flux[cell * FW + GW(tid)] = gsum.value() * (albedo / PI);
}

#endif
#endif // !LUT_ONLY
