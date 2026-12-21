// ---- Ray projection ----
// Start with ProjectionSum and sh_basis in samples.cu.
// See solve/ray_launch.py for fl_project and solve/fast_transport.py for sh_project.
// Compare moment and flux accumulation with _project in numpy_reference.py.

#ifndef LUT_ONLY

// Populate the projection tile after its direction weights are published.
// Rows 0..3 are weighted components; rows 4/5 are weighted trace/ground flux.
template <int Threads, int Stride = TW, bool TraceOnly = false, int Rays>
__device__ __forceinline__ void
projection_radiance(int tid, int count, int64_t begin, int64_t ray_base, const float *ray_rads,
                    const float *weights, const float (&ground_weight)[Rays],
                    float (&rad)[Rays][6 * Stride]) {
    static_assert(Stride >= TW, "E_PROJECTION_WAVE_STRIDE");
    for (int i = tid; i < count * TW; i += Threads) {
        const int r = i / TW, w = i % TW;
        // Keep the offset in scalar words through the last address calculation.
        const float *src = ray_rads + (begin + r - ray_base) * 4 * TW + 4 * w;
        const float4 v = *reinterpret_cast<const float4 *>(src);
        const float weight = weights[begin + r];
        const float trace = (v.x + v.y) + v.z;
        if constexpr (!TraceOnly) {
            rad[r][w] = v.x * weight;
            rad[r][Stride + w] = v.y * weight;
            rad[r][2 * Stride + w] = v.z * weight;
            rad[r][3 * Stride + w] = v.w * weight;
            rad[r][5 * Stride + w] = trace * ground_weight[r];
        }
        rad[r][4 * Stride + w] = trace * weight;
    }
}

#if (defined(FL_SPLIT_ON) && defined(LAUNCH_RAY_LIMIT)) || defined(FAST_VPROD_ON)
// Batch eight rays: every warp builds one basis row, all threads load weighted radiance,
// and each output combines the FP32 batch partials with Neumaier summation. No atomics.
#define FLP_THREADS 256
#define FLP_RAYS 8
#define FLP_WAVES ((TW + 1) / 2)
#define FLP_MOMENTS ((NMOM + 127) / 128)
// Entry point fl_project, section 21.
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
            sh_basis<true>(d[2], st, lane, y[warp], aa, bb, dd);
            if (lane == 0) {
                projection_cosines<true>(cd[warp], d[0], st);
                wg[warp] = ground_weight<true>(target, d, weights[rb + warp]);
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

#if defined(FAST_VPROD_ON) && defined(SH_ANGLE_BINS)
// One block owns the columns m = group, group + groups, ... for one cell.
// The first group also accumulates the four tensor moments and ground flux.
struct AngularProjection {
    static constexpr int groups = (K + 127) / 128 + 1;
    static constexpr int columns = SH_L / groups + 1;
    static constexpr int modes = 4 + columns * (SH_L + 1) - groups * columns * (columns - 1) / 2;
    static constexpr int pitch = modes + ((modes & 1) ? 2 : 1);  // odd shared-memory stride
    // Only the eight-wave vector path needs zero padding for aligned float4 loads.
    static constexpr int stride = FLP_WAVES == 8 ? (TW + 3) & ~3 : TW;
    static_assert(columns <= 8 && modes <= 128, "E_SH_PROJECTION_TILE");

    float basis[32][pitch], ground_weight[32], diagonal[SH_L + 1], up[3];
    alignas(16) float rad[32][6 * stride];

    __device__ static int moment_for(int group, int slot) {
        int offset = group == 0 ? 4 : 0;
        if (slot < offset)
            return slot;
        for (int m = group; m <= SH_L; m += groups) {
            const int width = SH_L + 1 - m;
            if (slot >= offset && slot < offset + width)
                return 4 + ix(m + slot - offset, m);
            offset += width;
        }
        return -1;  // padding in the final column group
    }

    __device__ void prepare(int tid, const float *dd) {
        if (tid <= SH_L)
            diagonal[tid] = dd[tid];
        if constexpr (stride > TW) {
            for (int i = tid; i < 32 * 6 * stride; i += FLP_THREADS)
                if (i % stride >= TW)
                    rad[i / (6 * stride)][i % (6 * stride)] = 0.f;
        }
    }

    __device__ void fill_column(float *dest, int m, float root, const float *d,
                                const float *aa, const float *bb) const {
        const float st = sqrtf(fmaf(d[0], d[0], d[1] * d[1]));
        const float mu = clip(d[2], -1.f, 1.f);
        const float cp = projection_azimuth(d[0], st);
        float c0 = 1.f, cm = cp, z0 = 0.28209479177387814f;
        for (int j = 1; j <= m; ++j) {
            z0 = (z0 * diagonal[j]) * st;
            if (j > 1) {
                const float next = fmaf(2.f * cp, cm, -c0);
                c0 = cm;
                cm = next;
            }
        }
        const float scale = m ? 1.4142135623730951f * cm : 1.f;
        projection_column<true, true>(dest, m, mu, z0, scale, root, aa, bb);
    }

    __device__ __forceinline__ static void add_four(float *part, const float *v, float factor) {
        const float4 data = *reinterpret_cast<const float4 *>(v);
        part[0] = fmaf(data.x, factor, part[0]);
        part[1] = fmaf(data.y, factor, part[1]);
        part[2] = fmaf(data.z, factor, part[2]);
        part[3] = fmaf(data.w, factor, part[3]);
    }

    __device__ __forceinline__ void
    add_ray(float *part, int ray, int slot, int row, int wave) const {
        const float factor = row < 4 ? 1.f : basis[ray][slot];
        const float *v = rad[ray] + row * stride + wave;
        if constexpr (FLP_WAVES == 8) {
            add_four(part, v, factor);
            add_four(part + 4, v + 4, factor);
        } else {
#pragma unroll
            for (int q = 0; q < FLP_WAVES; ++q)
                if (wave + q < TW)
                    part[q] = fmaf(v[q], factor, part[q]);
        }
    }

    __device__ __forceinline__ void
    accumulate(ProjectionSum *acc, int count, int slot, int row, int wave) const {
        float part[FLP_WAVES] = {};
        if (FLP_WAVES == 8 && count == 32) {
#pragma unroll 8
            for (int r = 0; r < 32; ++r)
                add_ray(part, r, slot, row, wave);
        } else {
            for (int r = 0; r < count; ++r)
                add_ray(part, r, slot, row, wave);
        }
#pragma unroll
        for (int q = 0; q < FLP_WAVES; ++q)
            acc[q].add(part[q]);
    }
};

// Split the ragged matrix product by harmonic order. A column recurrence
// belongs to exactly one block, and its basis is shared by all wavelengths.
// Entry point sh_project, section 21.
//   Compiled when: LUT_ONLY undefined; FAST_VPROD_ON defined and SH_ANGLE_BINS defined
//   Its section uses names of sections: 1 2 3
extern "C" __global__ void __launch_bounds__(256)
    sh_project(int cells, long long ray_lo, const int64_t *__restrict__ cell_off,
               const float *__restrict__ targets, const float *__restrict__ dirs,
               const float *__restrict__ weights, const float *__restrict__ aa,
               const float *__restrict__ bb, const float *__restrict__ dd,
               const float *__restrict__ ray_rads, float albedo,
               float *__restrict__ moments, float *__restrict__ flux) {
    constexpr int groups = AngularProjection::groups;
    constexpr int stride = AngularProjection::stride;
    const int group = blockIdx.x % groups, cell = blockIdx.x / groups, tid = threadIdx.x;
    if (cell >= cells)
        return;

    __shared__ AngularProjection tile;
    tile.prepare(tid, dd);
    // One target normal per cell. The trace-only groups never read it.
    if (group == 0 && tid < 3)
        tile.up[tid] = targets[9 * cell + 3 * tid + 2];
    __syncthreads();

    // Two sets of 128 threads consume the lower and upper wavelengths of each moment.
    const int slot = tid & 127, w0 = (tid >> 7) * FLP_WAVES;
    const int moment = AngularProjection::moment_for(group, slot);
    ProjectionSum acc[FLP_WAVES] = {}, ground{};

    // Eight threads per ray generate up to eight complete orders.
    const int ray = tid >> 3, column = tid & 7, m = group + groups * column;
    const int offset = (group == 0 ? 4 : 0) + column * (SH_L + 1 - group) - groups * column * (column - 1) / 2;
    const float root = m < SH_L ? sqrtf(fmaf(2.f, (float)m, 3.f)) : 0.f;
    const int64_t ce = cell_off[cell + 1];
    for (int64_t rb = cell_off[cell]; rb < ce; rb += 32) {
        const int nr = min((int64_t)32, ce - rb);
        if (ray < nr && m <= SH_L) {
            const float *d = dirs + 3 * (rb + ray);
            tile.fill_column(tile.basis[ray] + offset, m, root, d, aa, bb);
            if (group == 0 && column == 0) {
                const float dlz = fmaf(tile.up[2], d[2], fmaf(tile.up[1], d[1], tile.up[0] * d[0]));
                tile.ground_weight[ray] = weights[rb + ray] * fmaxf(0.f, dlz);
            }
        }
        if (group == 0) {
            __syncthreads();  // publish direction weights before staging the flux row
            projection_radiance<FLP_THREADS, stride>(tid, nr, rb, ray_lo, ray_rads, weights,
                                                     tile.ground_weight, tile.rad);
        } else {
            projection_radiance<FLP_THREADS, stride, true>(tid, nr, rb, ray_lo, ray_rads, weights,
                                                           tile.ground_weight, tile.rad);
        }
        __syncthreads();  // basis columns and weighted radiance are ready
        if (moment >= 0 && w0 < TW)
            tile.accumulate(acc, nr, slot, min(moment, 4), w0);
        if (group == 0 && tid < TW) {
            float part = 0.f;
            for (int r = 0; r < nr; ++r)
                part += tile.rad[r][5 * stride + tid];
            ground.add(part);
        }
        __syncthreads();  // release the tile for the next 32 rays
    }
    if (moment >= 0) {
#pragma unroll
        for (int q = 0; q < FLP_WAVES; ++q)
            if (w0 + q < TW)
                moments[((int64_t)cell * NMOM + moment) * TW + w0 + q] = acc[q].value();
    }
    if (group == 0 && tid < TW)
        flux[cell * FW + GW(tid)] = ground.value() * (albedo / PI);
}
#endif
#endif // !LUT_ONLY
