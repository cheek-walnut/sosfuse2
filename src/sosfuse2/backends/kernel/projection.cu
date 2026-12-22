// Ray-to-moment spherical-harmonic projection kernels:
//   - fl_project:    8-ray batches, 1 block per cell (used after first-light / ray-queue passes)
//   - sh_project:    32-ray batches, split across harmonic order groups (angular warm pass)
//   - sos_slim_proj: 32-ray batches reading pre-staged SH basis yb (direct / KSPLIT warm pass)
//
// All three produce the same 4 + K moments and ground flux with Neumaier compensated sums.
// Reference: backends/numpy_reference.py::_project.

#include "common/config.cuh"
#include "common/harmonics.cuh"
#include "common/polarization.cuh"
#include "common/policy.cuh"
#include "common/profiles.cuh"

// Load weighted ray radiance into shared tile rows:
//   0..3 = weighted Stokes tensor components, 4 = weighted trace, 5 = ground-weighted trace.
template <int Threads, int Stride = FW, bool TraceOnly = false, int Rays>
__device__ __forceinline__ void
projection_radiance(int tid, int count, int64_t begin, int64_t ray_base, const float *ray_rads,
                    const float *weights, const float (&ground_w)[Rays],
                    float (&rad)[Rays][6 * Stride]) {
    static_assert(Stride >= FW, "E_PROJECTION_WAVE_STRIDE");
    for (int i = tid; i < count * FW; i += Threads) {
        const int r = i / FW, w = i % FW;
        const float *src = ray_rads + (begin + r - ray_base) * 4 * FW + 4 * w;
        const float4 v = *reinterpret_cast<const float4 *>(src);
        const float weight = weights[begin + r];
        const float trace = (v.x + v.y) + v.z;
        if constexpr (!TraceOnly) {
            rad[r][w] = v.x * weight;
            rad[r][Stride + w] = v.y * weight;
            rad[r][2 * Stride + w] = v.z * weight;
            rad[r][3 * Stride + w] = v.w * weight;
            rad[r][5 * Stride + w] = trace * ground_w[r];
        }
        rad[r][4 * Stride + w] = trace * weight;
    }
}

// ============================================================================
// 1. fl_project (8-ray batches, one block per cell)
// ============================================================================

#define FLP_THREADS 256
#define FLP_RAYS 8
#define FLP_WAVES ((FW + 1) / 2)
#define FLP_MOMENTS ((NMOM + 127) / 128)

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
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nm = NMOM * FW;
    const int mo = tid % 128, wbase = (tid / 128) * FLP_WAVES;
    __shared__ float y[FLP_RAYS][K], cd[FLP_RAYS][33];
    __shared__ float rad[FLP_RAYS][6 * FW], wg[FLP_RAYS];
#ifdef AEROSOL_POL
    __shared__ PolRay pol_ray[FLP_RAYS];
    __shared__ PolProjection pol[FLP_RAYS];
#endif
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
#ifdef AEROSOL_POL
            pol[warp].prepare(pol_ray[warp], d, target, lane);
#endif
        }
        __syncthreads();
        projection_radiance<FLP_THREADS>(tid, nr, rb, ray_lo, ray_rads, weights, wg, rad);
        __syncthreads();
#pragma unroll
        for (int j = 0; j < FLP_MOMENTS; j++) {
            const int moment = mo + j * 128, sk = moment - 4;
#ifdef AEROSOL_POL
            if (moment >= 4 + K && moment < NMOM) {
                // The tile holds the four components already weighted.
                float part[FLP_WAVES] = {};
                for (int r = 0; r < nr; r++)
#pragma unroll
                    for (int q = 0; q < FLP_WAVES; q++)
                        if (wbase + q < FW) {
                            const float *v = rad[r] + wbase + q;
                            const float light[4] = {v[0], v[FW], v[2 * FW], v[3 * FW]};
                            part[q] += pol[r].moment(moment - (4 + K), light);
                        }
#pragma unroll
                for (int q = 0; q < FLP_WAVES; q++)
                    acc[j][q].add(part[q]);
                continue;
            }
#endif
            if (moment < NMOM) {
                float part[FLP_WAVES] = {};
                const int m = moment >= 4 ? LM.m[sk] : 0;
                for (int r = 0; r < nr; r++) {
                    const float yc = moment < 4 ? 1.f : y[r][sk] * cd[r][m];
                    const float *rrow = rad[r] + (moment < 4 ? moment : 4) * FW + wbase;
#pragma unroll
                    for (int q = 0; q < FLP_WAVES; q++)
                        if (wbase + q < FW)
                            part[q] = fmaf(rrow[q], yc, part[q]);
                }
#pragma unroll
                for (int q = 0; q < FLP_WAVES; q++)
                    acc[j][q].add(part[q]);
            }
        }
        if (tid < FW) {
            float part = 0.f;
            for (int r = 0; r < nr; r++)
                part += rad[r][5 * FW + tid];
            gsum.add(part);
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < FLP_MOMENTS; j++)
        if (mo + j * 128 < NMOM) {
#pragma unroll
            for (int q = 0; q < FLP_WAVES; q++)
                if (wbase + q < FW)
                    moments[(int64_t)cell * nm + (mo + j * 128) * FW + wbase + q] =
                        acc[j][q].value();
        }
    if (tid < FW)
        flux[cell * FW + tid] = gsum.value() * (albedo / PI);
}

// ============================================================================
// 2. sh_project (32-ray batches, split by harmonic order m)
// ============================================================================

struct AngularProjection {
    static constexpr int groups = (K + 127) / 128 + 1;
    static constexpr int columns = SH_L / groups + 1;
    static constexpr int modes = 4 + columns * (SH_L + 1) - groups * columns * (columns - 1) / 2;
    static constexpr int pitch = modes + ((modes & 1) ? 2 : 1);
    static constexpr int stride = FLP_WAVES == 8 ? (FW + 3) & ~3 : FW;
    static_assert(columns <= 8 && modes <= 128, "E_SH_PROJECTION_TILE");

    float basis[32][pitch], ground_w[32], diagonal[SH_L + 1], up[3];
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
        return -1;
    }

    __device__ void prepare(int tid, const float *dd) {
        if (tid <= SH_L)
            diagonal[tid] = dd[tid];
        if constexpr (stride > FW) {
            for (int i = tid; i < 32 * 6 * stride; i += FLP_THREADS)
                if (i % stride >= FW)
                    rad[i / (6 * stride)][i % (6 * stride)] = 0.f;
        }
    }

    __device__ void fill_column(float *dest, int m, float root, const float *d, const float *aa,
                                const float *bb) const {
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

    __device__ __forceinline__ void add_ray(float *part, int ray, int slot, int row,
                                            int wave) const {
        const float factor = row < 4 ? 1.f : basis[ray][slot];
        const float *v = rad[ray] + row * stride + wave;
        if constexpr (FLP_WAVES == 8) {
            add_four(part, v, factor);
            add_four(part + 4, v + 4, factor);
        } else {
#pragma unroll
            for (int q = 0; q < FLP_WAVES; ++q)
                if (wave + q < FW)
                    part[q] = fmaf(v[q], factor, part[q]);
        }
    }

    __device__ __forceinline__ void accumulate(ProjectionSum *acc, int count, int slot, int row,
                                               int wave) const {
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

extern "C" __global__ void __launch_bounds__(256)
    sh_project(int cells, long long ray_lo, const int64_t *__restrict__ cell_off,
               const float *__restrict__ targets, const float *__restrict__ dirs,
               const float *__restrict__ weights, const float *__restrict__ aa,
               const float *__restrict__ bb, const float *__restrict__ dd,
               const float *__restrict__ ray_rads, float albedo, float *__restrict__ moments,
               float *__restrict__ flux) {
    constexpr int groups = AngularProjection::groups;
    constexpr int stride = AngularProjection::stride;
    const int group = blockIdx.x % groups, cell = blockIdx.x / groups, tid = threadIdx.x;
    if (cell >= cells)
        return;

    __shared__ AngularProjection tile;
    tile.prepare(tid, dd);
    if (group == 0 && tid < 3)
        tile.up[tid] = targets[9 * cell + 3 * tid + 2];
    __syncthreads();

    const int slot = tid & 127, w0 = (tid >> 7) * FLP_WAVES;
    const int moment = AngularProjection::moment_for(group, slot);
    ProjectionSum acc[FLP_WAVES] = {}, ground{};

    const int ray = tid >> 3, column = tid & 7, m = group + groups * column;
    const int offset = (group == 0 ? 4 : 0) + column * (SH_L + 1 - group) -
                       groups * column * (column - 1) / 2;
    const float root = m < SH_L ? sqrtf(fmaf(2.f, (float)m, 3.f)) : 0.f;
    const int64_t ce = cell_off[cell + 1];
    for (int64_t rb = cell_off[cell]; rb < ce; rb += 32) {
        const int nr = min((int64_t)32, ce - rb);
        if (ray < nr && m <= SH_L) {
            const float *d = dirs + 3 * (rb + ray);
            tile.fill_column(tile.basis[ray] + offset, m, root, d, aa, bb);
            if (group == 0 && column == 0) {
                const float dlz =
                    fmaf(tile.up[2], d[2], fmaf(tile.up[1], d[1], tile.up[0] * d[0]));
                tile.ground_w[ray] = weights[rb + ray] * fmaxf(0.f, dlz);
            }
        }
        if (group == 0) {
            __syncthreads();  // Publish direction weights before staging the flux row.
            projection_radiance<FLP_THREADS, stride>(tid, nr, rb, ray_lo, ray_rads, weights,
                                                     tile.ground_w, tile.rad);
        } else {
            projection_radiance<FLP_THREADS, stride, true>(tid, nr, rb, ray_lo, ray_rads, weights,
                                                           tile.ground_w, tile.rad);
        }
        __syncthreads();  // All basis columns and weighted radiances are ready.
        if (moment >= 0 && w0 < FW)
            tile.accumulate(acc, nr, slot, min(moment, 4), w0);
        if (group == 0 && tid < FW) {
            float part = 0.f;
            for (int r = 0; r < nr; ++r)
                part += tile.rad[r][5 * stride + tid];
            ground.add(part);
        }
        __syncthreads();  // Finish reading the tile before loading the next 32 rays.
    }
    if (moment >= 0) {
#pragma unroll
        for (int q = 0; q < FLP_WAVES; ++q)
            if (w0 + q < FW)
                moments[((int64_t)cell * NMOM + moment) * FW + w0 + q] = acc[q].value();
    }
    if (group == 0 && tid < FW)
        flux[cell * FW + tid] = ground.value() * (albedo / PI);
}

// ============================================================================
// 3. sos_slim_proj (32-ray batches reading pre-staged SH basis yb)
// ============================================================================

#ifdef SPLIT_ACTIVE
#define SP_PARTS SPLIT_S
#else
#define SP_PARTS 1
#endif
#define SP_THREADS FAST_THREADS
constexpr int SP_MOMENTS = SP_THREADS / 2;
constexpr int SP_RAYS = 32;
constexpr int SP_WAVES = (FW + 1) / 2;

extern "C" __global__ void __launch_bounds__(SP_THREADS)
    sos_slim_proj(int cells, int nw, long long ray_base, const int64_t *cell_off,
                  const float *targets, const float *dirs, const float *weights,
                  const uint32_t *edge_off, const float *yb, const float *ray_rads, float albedo,
                  float *moments, float *flux) {
    (void)edge_off;
    __shared__ float y[SP_RAYS][SP_MOMENTS + 1], cd[SP_RAYS][33];
    __shared__ float rad[SP_RAYS][6 * FW], wg[SP_RAYS];
    const int cell = blockIdx.x;
    if (cell >= cells)
        return;
    const int tid = threadIdx.x, mi = tid % SP_MOMENTS;
    // The ground-only caller requests just the final projection row.
    const int mb = nw == -1 ? NMOM : (int)blockIdx.y * SP_MOMENTS;
    const int moment = mb + mi, wbase = (tid / SP_MOMENTS) * SP_WAVES, nm = NMOM * FW;
    const bool is_moment = moment < NMOM, is_flux = moment == NMOM;
    // projection_radiance stages four tensor rows followed by trace and flux.
    const int row = is_flux ? 5 : min(moment, 4);
    const bool harmonic = is_moment && moment >= 4;
    const int order = harmonic ? LM.m[moment - 4] : 0;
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
                projection_cosines(cd[tid], d[0], hypotf(d[0], d[1]));
                wg[tid] = ground_weight(target, d, weights[rb + tid]);
            }
            for (int i = tid; i < nr * SP_MOMENTS; i += SP_THREADS) {
                const int r = i / SP_MOMENTS, k = i % SP_MOMENTS, s = mb + k - 4;
                y[r][k] = (s >= 0 && s < K) ? yb[(rb + r - ray_base) * K + s] : 0.f;
            }
            __syncthreads();
            projection_radiance<SP_THREADS>(tid, nr, rb, ray_base, ray_rads, weights, wg, rad);
            __syncthreads();
            float sum[SP_WAVES] = {};
            if (is_moment || is_flux) {
                for (int r = 0; r < nr; ++r) {
                    const float basis = harmonic ? y[r][mi] * cd[r][order] : 1.f;
#pragma unroll
                    for (int q = 0; q < SP_WAVES; ++q)
                        if (wbase + q < FW)
                            sum[q] += rad[r][row * FW + wbase + q] * basis;
                }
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
        if (wbase + q < FW) {
            if (is_moment)
                moments[(int64_t)cell * nm + moment * FW + wbase + q] = total[q].value();
            else if (is_flux)
                flux[cell * FW + wbase + q] = total[q].value() * (albedo / PI);
        }
}
