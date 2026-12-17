// ---- Cell storage, scheduling and projection ----
// Read SharedViews in transport.cu and the workspace calculation in sh_layout.py.
// Follow select_cell and bind_shared before changing the order or publication of rays.
// Compare the moment and flux sums with _project in numpy_reference.py.

#ifndef LUT_ONLY

template <class Record>
__device__ __forceinline__ bool
Transport<Record>::select_cell(int &cell, int &part) const {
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

template <class Record>
__device__ __forceinline__ void
Transport<Record>::initialize_layers() {
    // Live-layer masks for up to 128 heights (two 64-bit words; 200 km grids have nh=71). The host
    // combined sidecar (sh_layout.combined_coefficients) and sos_vprod zero the same thin layers.
    if constexpr (TransportPolicy::thin_layers) {
        if (nh <= 128) {
            bool la[4] = {}, ls[4] = {};
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int idx = lane + 32 * b;
                if (idx < nh) {
                    const float r = hr[idx];
                    la[b] = ha[idx] > SKIP_TAU * r;
                    if constexpr (ProfilePolicy::strato)
                        ls[b] = st_density[idx] > SKIP_TAU * r;
                }
            }
            live_a = (unsigned long long)__ballot_sync(0xffffffffu, la[0]) |
                     ((unsigned long long)__ballot_sync(0xffffffffu, la[1]) << 32);
            live_a_hi = (unsigned long long)__ballot_sync(0xffffffffu, la[2]) |
                        ((unsigned long long)__ballot_sync(0xffffffffu, la[3]) << 32);
            if constexpr (ProfilePolicy::strato) {
                live_s = (unsigned long long)__ballot_sync(0xffffffffu, ls[0]) |
                         ((unsigned long long)__ballot_sync(0xffffffffu, ls[1]) << 32);
                live_s_hi = (unsigned long long)__ballot_sync(0xffffffffu, ls[2]) |
                            ((unsigned long long)__ballot_sync(0xffffffffu, ls[3]) << 32);
            }
        }
    }
}

template <class Record>
__device__ __forceinline__ typename Transport<Record>::SharedViews
Transport<Record>::bind_shared(int cell, int part, float *shared) {
    SharedViews memory;
    memory.nm = phase == 0 ? NMOM * TW : 0;
    if constexpr (TransportPolicy::global_accum) {
        const int64_t base = (int64_t)cell * memory.nm;
        memory.acc = moments + base;
        memory.error = moment_error + base;
        if constexpr (TransportPolicy::split_cells) {
            if (part > 0) {
                const int64_t stride = (int64_t)cells * memory.nm;
                memory.acc = split_scratch + 2 * (part - 1) * stride + base;
                memory.error = memory.acc + stride;
            }
        }
        memory.ground = (ProjectionSum *)shared;
    } else {
        memory.acc = shared;
        memory.error = shared + memory.nm;
        memory.ground = (ProjectionSum *)(memory.error + memory.nm);
    }
    memory.Y = (float *)(memory.ground + TW);
    memory.rads = memory.Y + nwarps * YPAD;
    if constexpr (TransportPolicy::fast_warm) {
        memory.err = nullptr;
        memory.cosdest = memory.rads + nwarps * 4 * TW;
        cell_B = memory.cosdest + nwarps * 33;
        float *cursor = cell_B + 12;
        warm_cm = cursor + warp * 33;
        cursor += nwarps * 33;
        if constexpr (SH_L == 32) {
            warm_c32 = cursor + warp * 4 * TW;
            cursor += nwarps * 4 * TW;
        } else {
            warm_c32 = nullptr;
        }
        ray_constants = cursor + warp * RAY_CONST_F;
        cursor += nwarps * RAY_CONST_F;
        PtBatch *pts_base = (PtBatch *)((((unsigned long long)cursor) + 15ull) & ~15ull);
        pts = pts_base + warp * TransportPolicy::batch_size;
        if constexpr (TransportPolicy::sort_rays) {
            rs_key = (unsigned char *)(pts_base + nwarps * TransportPolicy::batch_size);
            rs_perm = rs_key + 256;
        }
        return memory;
    }
    if constexpr (TransportPolicy::fast_first) {
        memory.err = nullptr;
        memory.cosdest = nullptr;
        float *cursor = (float *)(memory.ground + TW);
        FirstPoint *fpts_base = (FirstPoint *)((((unsigned long long)cursor) + 15ull) & ~15ull);
        fpts = fpts_base + warp * FAST_BATCH;
        float *after_fpts = (float *)(fpts_base + nwarps * FAST_BATCH);
        constexpr int fmp_stride = NCOMP + (ProfilePolicy::strato ? 2 : 1);
        constexpr int ground_floats = ProfilePolicy::strato ? 168 : 32;
        fmp = after_fpts + warp * ((FAST_BATCH + 1) * fmp_stride);
        after_fpts += nwarps * ((FAST_BATCH + 1) * fmp_stride);
        ground_phase = after_fpts + warp * ground_floats;
        after_fpts += nwarps * ground_floats;
        ray_constants = after_fpts + warp * RAY_CONST_F;
        after_fpts += nwarps * RAY_CONST_F;
        fB = after_fpts + warp * 12;
        return memory;
    }
    memory.err = memory.rads + nwarps * 4 * TW;
    memory.cosdest = memory.err + nwarps * 4 * TW;
    samples = (Record *)(memory.cosdest + nwarps * 33);
    ray_constants = (float *)(samples + nwarps) + warp * RAY_CONST_F;
    constexpr int ground_stride =
        TransportPolicy::ground_fused && !TransportPolicy::split_rays && phase != 2 ? 162 : 32;
    ground_phase = (float *)(samples + nwarps) + nwarps * RAY_CONST_F + warp * ground_stride;
    if constexpr (TransportPolicy::batched_points) {
        pts = (PtBatch *)((float *)(samples + nwarps) + nwarps * RAY_CONST_F + nwarps * 32) +
              warp * TransportPolicy::batch_size;
        if constexpr (TransportPolicy::slim_rays)
            pts =
                (PtBatch *)((((unsigned long long)(pts - warp * TransportPolicy::batch_size)) +
                             15) &
                            ~15ull) +
                warp * TransportPolicy::batch_size;
        if constexpr (TransportPolicy::sort_rays) {
            rs_key = (unsigned char *)(pts - warp * TransportPolicy::batch_size +
                                       nwarps * TransportPolicy::batch_size);
            rs_perm = rs_key + 256;
        }
    }
    return memory;
}

template <class Record>
__device__ __forceinline__ void
Transport<Record>::initialize_outputs(int cell, const SharedViews &memory) {
    if constexpr (TransportPolicy::split_rays) {
        // Empty cells have no completing ray; their own block publishes zeros.
        if constexpr (!TransportPolicy::slim_rays) {
            if (cell_off[cell] == cell_off[cell + 1]) {
                float zero = 0.f;
                for (int k = tid; k < memory.nm; k += blockDim.x)
                    memory.acc[k] = zero;
                for (int w = tid; w < TW; w += blockDim.x)
                    flux[cell * FW + GW(w)] = zero * (albedo / PI);
            }
        }
    } else {
        for (int k = tid; k < memory.nm; k += blockDim.x) {
            memory.acc[k] = 0.f;
            memory.error[k] = 0.f;
        }
        for (int w = tid; w < TW; w += blockDim.x)
            memory.ground[w] = {};
        SECTION_SYNC(__syncthreads());
    }
}

// Stable descending segment-count order, with the original slot as tie break.
// The whole block builds and publishes each window before any warp reads it.
template <class Record>
__device__ __forceinline__ void
Transport<Record>::schedule_window(int64_t window, int count) {
    for (int t = tid; t < count; t += blockDim.x) {
        int64_t ray = window + t;
        rs_key[t] =
            (unsigned char)min((int64_t)255, (int64_t)(edge_off[ray + 1] - edge_off[ray]));
    }
    __syncthreads();
    for (int t = tid; t < count; t += blockDim.x) {
        const int key = rs_key[t];
        int rank = 0;
        for (int j = 0; j < count; ++j)
            rank += (rs_key[j] > key) || (rs_key[j] == key && j < t);
        rs_perm[rank] = (unsigned char)t;
    }
    __syncthreads();
}

template <class Record>
__device__ __forceinline__ int64_t
Transport<Record>::ordered_ray(int64_t slot, int64_t window) const {
    if constexpr (TransportPolicy::sort_rays)
        return window + (int64_t)rs_perm[slot - window];
    else
        return slot;
}

// The last published ray owns projection. Fences precede reads of other
// warps' radiance; moments retain cell-ray order and compensated accumulation.
template <class Record>
__device__ __forceinline__ void
Transport<Record>::project_completed_cell(int cell, int64_t ray_lo, int64_t cb, int64_t ce,
                                          const SharedViews &memory, const float *target,
                                          float *y, float *cd) {

    // Last ray of this cell: project rays cb..ce-1 in order (== original
    // round-then-warp order).
    __threadfence();
    float *mrow = moments + (int64_t)cell * memory.nm;
    float *error = moment_error + (int64_t)cell * memory.nm;
    ProjectionSum gsum{};
#pragma unroll 1
    for (int64_t r = cb; r < ce; r++) {
        const float *drow = dirs + 3 * r;
        const float st = hypotf(drow[0], drow[1]);
        sh_basis(drow[2], st, lane, y, aa, bb, dd);
        if (lane == 0) {
            float cp = st > 1e-12f ? (float)(drow[0] / st) : 1.f;
            cp = clip(cp, -1, 1);
            cd[0] = 1;
            cd[1] = cp;
            for (int m = 2; m <= 32; m++)
                cd[m] = (2.f * cp) * cd[m - 1] - cd[m - 2];
        }
        __syncwarp();
        const float *rr = ray_rads + (r - ray_lo) * 4 * TW;
        float wt = weights[r];
#pragma unroll 1
        for (int k = lane; k < memory.nm; k += 32) {
            int moment = k / TW, w = k % TW;
            float v;
            if (moment < 4)
                v = __ldcg(rr + 4 * w + moment) * wt;
            else {
                int sk = moment - 4;
                int m = LM.m[sk];
                float tr =
                    (__ldcg(rr + 4 * w) + __ldcg(rr + 4 * w + 1)) + __ldcg(rr + 4 * w + 2);
                v = (tr * wt) * (y[sk] * cd[m]);
            }
            ProjectionSum a = r == cb ? ProjectionSum{} : ProjectionSum{mrow[k], error[k]};
            a.add(v);
            error[k] = a.error;
            mrow[k] = r + 1 == ce ? a.value() : a.sum;
        }
        if (lane < TW) {
            int w = lane;
            float dlz = 0;
            for (int k = 0; k < 3; k++)
                dlz += target[3 * k + 2] * drow[k];
            float tr = (__ldcg(rr + 4 * w) + __ldcg(rr + 4 * w + 1)) + __ldcg(rr + 4 * w + 2),
                  wg = weights[r] * fmaxf(0.f, (float)dlz);
            gsum.add(tr * wg);
        }
        __syncwarp();
    }
    if (lane < TW)
        flux[cell * FW + GW(lane)] = gsum.value() * (albedo / PI);
}

template <class Record>
__device__ __forceinline__ void
Transport<Record>::publish_ray(int cell, int64_t ray, int64_t ray_lo, const SharedViews &memory,
                               const float *target, float *y, float *rad, float *cd) {
    __syncwarp();
    for (int k = lane; k < 4 * TW; k += 32)
        ray_rads[(ray - ray_lo) * 4 * TW + k] = rad[k];
    if constexpr (!TransportPolicy::ray_limit) {
        __threadfence();
        __syncwarp();
        const int64_t cb = cell_off[cell], ce = cell_off[cell + 1];
        int done = 0;
        if (lane == 0)
            done = atomicAdd(ray_sync + 1 + cell, 1);
        done = __shfl_sync(0xffffffff, done, 0);
        if (done == (int)(ce - cb) - 1)
            project_completed_cell(cell, ray_lo, cb, ce, memory, target, y, cd);
    }
}

template <class Record>
__device__ __forceinline__ int
Transport<Record>::owning_cell(int64_t ray) const {
    int lo = 0, hi = cells;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (cell_off[mid] <= ray)
            lo = mid;
        else
            hi = mid - 1;
    }
    return lo;
}
#endif // !LUT_ONLY
