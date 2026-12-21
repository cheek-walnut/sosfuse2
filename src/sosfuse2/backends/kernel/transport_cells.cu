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
    if constexpr (TransportPolicy::thin_layers) {
        live_a = LayerMask::from_grid(nh, lane, hr, ha);
        if constexpr (ProfilePolicy::strato)
            live_s = LayerMask::from_grid(nh, lane, hr, st_density);
    }
}

// Partition the block's dynamic shared memory in declaration order. All wide
// alignment is applied to the start of an array, before selecting a warp.
// The host reserves these arrays in backends/sh_layout.py.
struct SharedStorage {
    unsigned char *base;
    int warp, warps;
    unsigned int used = 0;

    template <class T>
    __device__ __forceinline__ T *array(int count) {
        // Every allocation consumes whole words. Only vector arrays need padding.
        static_assert(sizeof(T) % sizeof(float) == 0, "E_SHARED_WORDS");
        static_assert(alignof(T) <= alignof(float4), "E_SHARED_ALIGNMENT");
        constexpr unsigned int mask = alignof(T) - 1;
        const unsigned int offset = alignof(T) > alignof(float) ? (used + mask) & ~mask : used;
        used = offset + count * sizeof(T);
        return reinterpret_cast<T *>(base + offset);
    }

    template <class T>
    __device__ __forceinline__ T *per_warp(int count) {
        return array<T>(warps * count) + warp * count;
    }
};

template <class Record>
__device__ __forceinline__ typename Transport<Record>::SharedViews
Transport<Record>::bind_shared(int cell, int part, float *shared) {
    SharedStorage storage{reinterpret_cast<unsigned char *>(shared), warp, nwarps};
    SharedViews memory{};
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
    } else {
        memory.acc = storage.array<float>(memory.nm);
        memory.error = storage.array<float>(memory.nm);
    }
    memory.ground = storage.array<ProjectionSum>(TW);

    // Fast first light publishes individual rays, with no local projection.
    if constexpr (TransportPolicy::fast_first) {
        fpts = storage.per_warp<FirstPoint>(FAST_BATCH);
        first_panels = storage.per_warp<PanelSample>(FAST_BATCH + 1);
        ground_phase = storage.per_warp<float>(ProfilePolicy::strato ? 168 : 32);
        frame = storage.per_warp<RayFrame>(1);
        fB = storage.per_warp<float>(12);
        return memory;
    }

    // A cell reduction can read every warp's row.
    memory.Y = storage.array<float>(nwarps * YPAD);
    memory.rads = storage.array<float>(nwarps * 4 * TW);
    if constexpr (!TransportPolicy::fast_warm)
        memory.err = storage.array<float>(nwarps * 4 * TW);
    memory.cosdest = storage.array<float>(nwarps * 33);

    if constexpr (TransportPolicy::fast_warm) {
        cell_B = storage.array<float>(12);
        warm_cm = storage.per_warp<float>(33);
        if constexpr (SH_L == 32)
            warm_c32 = storage.per_warp<float>(4 * TW);
        frame = storage.per_warp<RayFrame>(1);
    } else {
        samples = storage.array<Record>(nwarps);
        frame = storage.per_warp<RayFrame>(1);
        constexpr bool fused_scratch =
            TransportPolicy::ground_fused && !TransportPolicy::split_rays && phase != 2;
        ground_phase = storage.per_warp<float>(fused_scratch ? 162 : 32);
    }
    if constexpr (TransportPolicy::batched_points)
        pts = storage.per_warp<PtBatch>(TransportPolicy::batch_size);
    if constexpr (TransportPolicy::sort_rays)
        order = storage.array<RayOrder>(1);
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
        order->key[t] =
            (unsigned char)min((int64_t)255, (int64_t)(edge_off[ray + 1] - edge_off[ray]));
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

template <class Record>
__device__ __forceinline__ int64_t
Transport<Record>::ordered_ray(int64_t slot, int64_t window) const {
    if constexpr (TransportPolicy::sort_rays)
        return window + (int64_t)order->permutation[slot - window];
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
        if (lane == 0)
            projection_cosines(cd, drow[0], st);
        __syncwarp();
        const float *rr = ray_rads + (r - ray_lo) * 4 * TW;
        const float weight = weights[r];
#pragma unroll 1
        for (int k = lane; k < memory.nm; k += 32) {
            const ProjectionRay<true> ray{rr + 4 * (k % TW)};
            ProjectionSum a = r == cb ? ProjectionSum{} : ProjectionSum{mrow[k], error[k]};
            a.add(ray.moment(k / TW, weight, y, cd));
            error[k] = a.error;
            mrow[k] = r + 1 == ce ? a.value() : a.sum;
        }
        if (lane < TW) {
            const ProjectionRay<true> ray{rr + 4 * lane};
            gsum.add(ray.trace() * ground_weight(target, drow, weight));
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
#endif // !LUT_ONLY
