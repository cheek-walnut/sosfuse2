#pragma once

// A warp traces one ray. A cell either waits for the last queued ray
// or projects a round of warps before their shared rows are reused.
#include "geometry.cuh"
#include "harmonics.cuh"
#include "polarization.cuh"
#include "policy.cuh"

struct FusedCells {
    static constexpr int phase = K_PHASE;
    int cells = 0;
    const int64_t *cell_off = nullptr;
    const float *starts = nullptr, *targets = nullptr, *dirs = nullptr, *weights = nullptr;
    const uint32_t *edge_off = nullptr;
    const float *aa = nullptr, *bb = nullptr, *dd = nullptr;

    float albedo = 0;
    float *moments = nullptr, *moment_error = nullptr, *flux = nullptr;
    const int *cell_order = nullptr;
    float *split_scratch = nullptr;
    ProjectionSum *split_flux = nullptr;
    int *split_count = nullptr;
#ifdef EXP_SECTION_CLOCKS
    unsigned long long *section_clocks = nullptr;
#endif
    float *ray_rads = nullptr;
    int *ray_sync = nullptr;

    int tid = 0, lane = 0, warp = 0, nwarps = 0;
#ifdef EXP_SECTION_CLOCKS
    unsigned long long section_cycles[8] = {}, section_begin = 0, total_begin = 0;
#endif
#ifdef AEROSOL_POL
    PolScratch *pol = nullptr; // this warp's row
#endif

    float *cell_B = nullptr;
    struct RayOrder {
        unsigned char key[256], permutation[256];
    };
    RayOrder *order = nullptr;

    struct WarpRows {
        float *y, *rad, *rc, *cd;
    };

    struct SharedViews {
        int nm;
        float *acc, *error;
        ProjectionSum *ground;
        float *Y, *rads, *err, *cosdest;

        __device__ __forceinline__ WarpRows rows(int warp) const {
            return {Y + warp * YPAD, rads + warp * 4 * FW, err ? err + warp * 4 * FW : nullptr,
                    cosdest + warp * 33};
        }
    };

    __device__ __forceinline__ bool select_cell(int &cell, int &part) const {
        if constexpr (TransportPolicy::split_cells) {
            if (cell >= cells * SPLIT_S)
                return false;
            const int unit = cell_order[cell];
            cell = unit / SPLIT_S;
            part = unit % SPLIT_S;
        } else {
            if constexpr (!TransportPolicy::slim_rays)
                if (cell >= cells)
                    return false;
            if constexpr (TransportPolicy::queue_cells)
                cell = cell_order[cell];
        }
        return true;
    }

    __device__ __forceinline__ void initialize_outputs(int cell, const SharedViews &memory) {
        if constexpr (TransportPolicy::split_rays) {
            if constexpr (!TransportPolicy::slim_rays) {
                if (cell_off[cell] == cell_off[cell + 1]) {
                    float zero = 0.f;
                    for (int k = tid; k < memory.nm; k += blockDim.x)
                        memory.acc[k] = zero;
                    for (int w = tid; w < FW; w += blockDim.x)
                        flux[cell * FW + w] = zero * (albedo / PI);
                }
            }
        } else {
            for (int k = tid; k < memory.nm; k += blockDim.x) {
                memory.acc[k] = 0.f;
                memory.error[k] = 0.f;
            }
            for (int w = tid; w < FW; w += blockDim.x)
                memory.ground[w] = {};
            SECTION_SYNC(__syncthreads());
        }
    }

    // With a launch limit the host projects the whole span after all launches finish.
    template <class Rays>
    __device__ __forceinline__ void trace_queued_rays(const SharedViews &memory, Rays &rays) {
        const int64_t ray_lo = cell_off[0], ray_hi = cell_off[cells];
        int limit = 0;
        if constexpr (TransportPolicy::ray_limit)
            limit = ray_sync[1 + cells];
        for (;;) {
            int q = 0;
            if (lane == 0)
                q = atomicAdd(ray_sync, 1);
            q = __shfl_sync(0xffffffff, q, 0);
            if ((TransportPolicy::ray_limit && q >= limit) || ray_lo + q >= ray_hi)
                break;
            const int64_t ray = ray_lo + q;
            const int cell = cell_for_ray(cell_off, cells, ray);
            const float *p = starts + 5 * (int64_t)cell, *target = targets + 9 * cell;
            float B[9];
            for (int k = 0; k < 9; ++k)
                B[k] = target[k];

            const auto rows = memory.rows(warp);
            rays.trace_ray(ray, p, target, B, rows);
            publish_ray(cell, ray, ray_lo, memory, target, rows);
        }
    }

    __device__ __forceinline__ void publish_ray(int cell, int64_t ray, int64_t ray_lo,
                                                const SharedViews &memory, const float *target,
                                                const WarpRows &rows) {
        __syncwarp();
        for (int k = lane; k < 4 * FW; k += 32)
            ray_rads[(ray - ray_lo) * 4 * FW + k] = rows.rad[k];
        if constexpr (!TransportPolicy::ray_limit) {
            __threadfence();
            __syncwarp();
            const int64_t cb = cell_off[cell], ce = cell_off[cell + 1];
            int done = 0;
            if (lane == 0)
                done = atomicAdd(ray_sync + 1 + cell, 1);
            done = __shfl_sync(0xffffffff, done, 0);
            if (done == (int)(ce - cb) - 1)
                project_completed_cell(cell, ray_lo, cb, ce, memory, target, rows.y, rows.cd);
        }
    }

    __device__ __forceinline__ void project_completed_cell(int cell, int64_t ray_lo, int64_t cb, int64_t ce,
                                                           const SharedViews &memory, const float *target,
                                                           float *y, float *cd) {
        __threadfence();
        float *mrow = moments + (int64_t)cell * memory.nm;
        float *error = moment_error + (int64_t)cell * memory.nm;
        ProjectionSum gsum{};
#pragma unroll 1
        for (int64_t r = cb; r < ce; r++) {
            const float *drow = dirs + 3 * r;
            const float st = hypotf(drow[0], drow[1]);
            sh_basis(drow[2], st, lane, y, aa, bb, dd);
            if (lane == 0)
                projection_cosines(cd, drow[0], st);
            __syncwarp();
#ifdef AEROSOL_POL
            pol->projection.prepare(pol->ray, drow, target, lane);
#endif
            const float *rr = ray_rads + (r - ray_lo) * 4 * FW;
            const float weight = weights[r];
#pragma unroll 1
            for (int k = lane; k < memory.nm; k += 32) {
                const ProjectionRay<true> ray{rr + 4 * (k % FW)};
                ProjectionSum a = r == cb ? ProjectionSum{} : ProjectionSum{mrow[k], error[k]};
#ifdef AEROSOL_POL
                if (k / FW >= 4 + K) {
                    const float light[4] = {ray.read(0), ray.read(1), ray.read(2), ray.read(3)};
                    a.add(weight * pol->projection.moment(k / FW - (4 + K), light));
                } else
#endif
                    a.add(ray.moment(k / FW, weight, y, cd));
                error[k] = a.error;
                mrow[k] = r + 1 == ce ? a.value() : a.sum;
            }
            if (lane < FW) {
                const ProjectionRay<true> ray{rr + 4 * lane};
                gsum.add(ray.trace() * ground_weight(target, drow, weight));
            }
            __syncwarp();
        }
        if (lane < FW)
            flux[cell * FW + lane] = gsum.value() * (albedo / PI);
    }

    // The block must agree on the ray order for both tracing and projection.
    template <class Rays>
    __device__ __forceinline__ void trace_cell_rays(int cell, int part, const SharedViews &memory,
                                                    Rays &rays) {
        const float *p = starts + 5 * (int64_t)cell, *target = targets + 9 * cell;
        const float *B_ptr;
        [[maybe_unused]] float B_local[9];
        if constexpr (TransportPolicy::compact_warm) {
            if (tid < 9)
                cell_B[tid] = target[tid];
            __syncthreads();
            B_ptr = cell_B;
        } else {
            for (int k = 0; k < 9; ++k)
                B_local[k] = target[k];
            B_ptr = B_local;
        }
        int64_t begin = cell_off[cell], end = cell_off[cell + 1];
        if constexpr (TransportPolicy::split_cells) {
            const int64_t count = end - begin;
            const int64_t b = begin + count * part / SPLIT_S;
            const int64_t e = begin + count * (part + 1) / SPLIT_S;
            begin = b;
            end = e;
        }
        for (int64_t round = begin; round < end; round += nwarps) {
            int64_t window = 0;
            if constexpr (TransportPolicy::sort_rays) {
                const int width = 32 * nwarps;
                window = begin + ((round - begin) / width) * width;
                const int count = (int)min((int64_t)width, end - window);
                if (round == window)
                    schedule_window(window, count);
            }
            int64_t ray = round + warp;
            if constexpr (TransportPolicy::sort_rays)
                ray = ray < end ? ordered_ray(ray, window) : end;

            if (ray < end)
                rays.trace_ray(ray, p, target, B_ptr, memory.rows(warp));
            if (phase == 2)
                SECTION_SYNC(__syncwarp());
            else
                SECTION_SYNC(__syncthreads());
            if (phase != 2 && !TransportPolicy::no_output)
                accumulate_round(round, end, window, memory, target);
            if (phase != 2)
                SECTION_SYNC(__syncthreads());
        }
    }

    __device__ __forceinline__ void schedule_window(int64_t window, int count) {
        for (int t = tid; t < count; t += blockDim.x) {
            const int64_t ray = window + t;
            order->key[t] = (unsigned char)min((int64_t)255, (int64_t)(edge_off[ray + 1] - edge_off[ray]));
        }
        __syncthreads();
        for (int t = tid; t < count; t += blockDim.x) {
            const int key = order->key[t];
            int rank = 0;
            for (int j = 0; j < count; ++j)
                rank += (order->key[j] > key) || (order->key[j] == key && j < t);
            order->permutation[rank] = (unsigned char)t;
        }
        __syncthreads();
    }

    __device__ __forceinline__ int64_t ordered_ray(int64_t slot, int64_t window) const {
        if constexpr (TransportPolicy::sort_rays)
            return window + (int64_t)order->permutation[slot - window];
        return slot;
    }

    __device__ __forceinline__ void accumulate_round(int64_t round, int64_t end, int64_t window,
                                                     const SharedViews &memory, const float *target) {
        SECTION_BEGIN()
        const int count = min((int64_t)nwarps, end - round);
        for (int k = tid; k < memory.nm; k += blockDim.x) {
            const int moment = k / FW, w = k % FW;
            ProjectionSum acc{memory.acc[k], memory.error[k]};
            for (int wp = 0; wp < count; ++wp) {
                const ProjectionRay<false> ray{memory.rads + 4 * (wp * FW + w)};
                const float weight = weights[ordered_ray(round + wp, window)];
#ifdef AEROSOL_POL
                if (moment >= 4 + K)
                    acc.add(weight * pol[wp - warp].projection.moment(moment - (4 + K), ray.components));
                else
#endif
                    acc.add(ray.moment(moment, weight, memory.Y + wp * YPAD, memory.cosdest + wp * 33));
            }
            memory.acc[k] = acc.sum;
            memory.error[k] = acc.error;
        }
        for (int w = tid; w < FW; w += blockDim.x) {
            for (int wp = 0; wp < count; ++wp) {
                const int64_t index = ordered_ray(round + wp, window);
                const ProjectionRay<false> ray{memory.rads + 4 * (wp * FW + w)};
                memory.ground[w].add(ray.trace() * ground_weight(target, dirs + 3 * index, weights[index]));
            }
        }
        SECTION_END(5)
    }

    __device__ __forceinline__ void finish_cell(int cell, int split_part, const SharedViews &memory) {
        if constexpr (TransportPolicy::split_rays || TransportPolicy::no_output || phase == 2) {
            return;
        } else if constexpr (TransportPolicy::split_cells) {
            finish_split_cell(cell, split_part, memory);
        } else {
            if constexpr (phase == 0)
                for (int k = tid; k < memory.nm; k += blockDim.x)
                    moments[(int64_t)cell * memory.nm + k] = memory.acc[k] + memory.error[k];
            for (int w = tid; w < FW; w += blockDim.x)
                flux[cell * FW + w] = memory.ground[w].value() * (albedo / PI);
        }
    }

    // The last block merges partial sums in part order, independent of arrival order.
    __device__ __forceinline__ void finish_split_cell(int cell, int part, const SharedViews &memory) {
        for (int w = tid; w < FW; w += blockDim.x)
            split_flux[((int64_t)part * cells + cell) * FW + w] = memory.ground[w];
        __threadfence();
        __syncthreads();
        const bool last = tid == 0 && atomicAdd(split_count + cell, 1) == SPLIT_S - 1;
        if (!__syncthreads_or(last))
            return;
        __threadfence();
        for (int w = tid; w < FW; w += blockDim.x) {
            ProjectionSum ground{};
            for (int q = 0; q < SPLIT_S; ++q) {
                const auto *v = split_flux + ((int64_t)q * cells + cell) * FW + w;
                ground.add(__ldcg(&v->sum));
                ground.add(__ldcg(&v->error));
            }
            flux[cell * FW + w] = ground.value() * (albedo / PI);
        }
        if constexpr (phase == 0) {
            const int64_t stride = (int64_t)cells * memory.nm;
            for (int k = tid; k < memory.nm; k += blockDim.x) {
                const int64_t idx = (int64_t)cell * memory.nm + k;
                ProjectionSum value{__ldcg(moments + idx), __ldcg(moment_error + idx)};
                for (int q = 1; q < SPLIT_S; ++q) {
                    const float *row = split_scratch + 2 * (q - 1) * stride + idx;
                    value.add(__ldcg(row));
                    value.add(__ldcg(row + stride));
                }
                moments[idx] = value.value();
            }
        }
    }
};
