// ---- Fused launch and cell loops ----
// Start at sos_fused for launch arguments and run for the choice of ray loop.
// Read transport.cu for the fields and transport_cells.cu for storage and projection.
// Compare the cell sums with _project in numpy_reference.py.

#ifndef LUT_ONLY

// Each warp claims a queue slot. A ray-limit launch stops at the host's
// boundary and leaves completion/projection to the selected output policy.
template <class Record>
__device__ __forceinline__ void
Transport<Record>::trace_queued_rays(const SharedViews &memory) {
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
        const int cell = owning_cell(ray);
        if constexpr (TransportPolicy::fast_first) {
            trace_fast_first_ray(cell, ray, ray_lo);
        } else {
            const float *p = starts + 5 * (int64_t)cell, *target = targets + 9 * cell;
            float B[9];
            for (int k = 0; k < 9; ++k)
                B[k] = target[k];
            float *y = memory.Y + warp * YPAD, *rad = memory.rads + warp * 4 * TW;
            float *rc = memory.err + warp * 4 * TW, *cd = memory.cosdest + warp * 33;
            trace_ray(cell, ray, p, target, B, y, rad, rc, cd);
            publish_ray(cell, ray, ray_lo, memory, target, y, rad, cd);
        }
    }
}

// Consume one complete round in warp order.
template <class Record>
__device__ __forceinline__ void
Transport<Record>::accumulate_round(int64_t round, int64_t end, int64_t window,
                                    const SharedViews &memory, const float *target) {

    SECTION_BEGIN()
    for (int k = tid; k < memory.nm; k += blockDim.x) {
        int moment = k / TW, w = k % TW;
        ProjectionSum acc{memory.acc[k], memory.error[k]};
        for (int wp = 0; wp < nwarps; wp++)
            if (round + wp < end) {
                float *rr = memory.rads + wp * 4 * TW;
                float wt = weights[ordered_ray(round + wp, window)], v;
                if (moment < 4)
                    v = rr[4 * w + moment] * wt;
                else {
                    int sk = moment - 4;
                    int m = LM.m[sk];
                    float tr = (rr[4 * w] + rr[4 * w + 1]) + rr[4 * w + 2];
                    v = (tr * wt) * (memory.Y[wp * YPAD + sk] * memory.cosdest[wp * 33 + m]);
                }
                acc.add(v);
            }
        memory.acc[k] = acc.sum;
        memory.error[k] = acc.error;
    }
    for (int w = tid; w < TW; w += blockDim.x)
        for (int wp = 0; wp < nwarps; wp++)
            if (round + wp < end) {
                int64_t rridx = ordered_ray(round + wp, window);
                const float *d = dirs + 3 * rridx;
                float dlz = 0;
                for (int k = 0; k < 3; k++)
                    dlz += target[3 * k + 2] * d[k];
                float *rr = memory.rads + wp * 4 * TW,
                      tr = (rr[4 * w] + rr[4 * w + 1]) + rr[4 * w + 2],
                      wt = weights[rridx] * fmaxf(0.f, (float)dlz);
                memory.ground[w].add(tr * wt);
            }
    SECTION_END(5)
}

template <class Record>
__device__ __forceinline__ void
Transport<Record>::trace_cell_rays(int cell, int part, const SharedViews &memory) {
    const float *p = starts + 5 * (int64_t)cell, *target = targets + 9 * cell;
    const float *B_ptr;
    float B_local[9];
    if constexpr (TransportPolicy::fast_warm) {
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
        float *y = memory.Y + warp * YPAD, *rad = memory.rads + warp * 4 * TW;
        float *rc = memory.err ? memory.err + warp * 4 * TW : nullptr;
        float *cd = memory.cosdest + warp * 33;
        if (ray < end)
            trace_ray(cell, ray, p, target, B_ptr, y, rad, rc, cd);
        // Phase 2 has only warp-private consumers; other phases consume all
        // warps' radiance and therefore require both block barriers.
        if (phase == 2)
            SECTION_SYNC(__syncwarp());
        else
            SECTION_SYNC(__syncthreads());
        if (phase != 2 && !NOOUT_ON)
            accumulate_round(round, end, window, memory, target);
        if (phase != 2)
            SECTION_SYNC(__syncthreads());
    }
}

template <class Record>
__device__ __forceinline__ void
Transport<Record>::finish_cell(int cell, int split_part, const SharedViews &memory) {
    if constexpr (!TransportPolicy::split_cells && !TransportPolicy::split_rays) {
        if (phase == 0 && !NOOUT_ON)
            for (int k = tid; k < memory.nm; k += blockDim.x)
                moments[(int64_t)cell * memory.nm + k] = memory.acc[k] + memory.error[k];
    }
    if constexpr (!TransportPolicy::split_rays) {

        if constexpr (TransportPolicy::split_cells) {
            if (phase != 2 && !NOOUT_ON) {
                for (int w = tid; w < TW; w += blockDim.x)
                    split_flux[((int64_t)split_part * cells + cell) * TW + w] =
                        memory.ground[w];
                __threadfence();
                __syncthreads();
                int split_last = 0;
                if (tid == 0)
                    split_last = atomicAdd(split_count + cell, 1) == SPLIT_S - 1;
                split_last = __syncthreads_or(split_last);
                if (split_last) {
                    __threadfence();
                    for (int w = tid; w < TW; w += blockDim.x) {
                        ProjectionSum g{};
                        for (int q = 0; q < SPLIT_S; q++) {
                            const auto *v = split_flux + ((int64_t)q * cells + cell) * TW + w;
                            g.add(__ldcg(&v->sum));
                            g.add(__ldcg(&v->error));
                        }
                        flux[cell * FW + GW(w)] = g.value() * (albedo / PI);
                    }
                    if (phase == 0)
                        for (int k = tid; k < memory.nm; k += blockDim.x) {
                            const int64_t idx = (int64_t)cell * memory.nm + k;
                            const int64_t stride = (int64_t)cells * memory.nm;
                            ProjectionSum v{__ldcg(moments + idx), __ldcg(moment_error + idx)};
                            for (int q = 1; q < SPLIT_S; q++) {
                                const float *row = split_scratch + 2 * (q - 1) * stride + idx;
                                v.add(__ldcg(row));
                                v.add(__ldcg(row + stride));
                            }
                            moments[idx] = v.value();
                        }
                }
            }
        } else {
            if (phase != 2 && !NOOUT_ON)
                for (int w = tid; w < TW; w += blockDim.x)
                    flux[cell * FW + GW(w)] = memory.ground[w].value() * (albedo / PI);
        }
    }
}

template <class Record>
__device__ __forceinline__ void
Transport<Record>::run() {
    profile = ProfileParams{height,      sun_h + nsh, profile_table, profile_mask,
                            air_surface, st_center,   st_sigma,      st_norm};
    optics = ExtinctionParams{profile, ext, st_ext};
    if constexpr (TransportPolicy::column_records) {
        if constexpr (TransportPolicy::slim_rays)
            sinv_mode = 2;
        else
            sinv_mode = (!first && phase != 2) ? ((const int *)query)[0] : 0;
        column_rows = ColumnRecord::rows(query);
        slim_base = ((const int64_t *)query)[2];
    }
    int cell = blockIdx.x, split_part = 0;
    if (!select_cell(cell, split_part))
        return;
    tid = threadIdx.x;
    lane = tid & 31;
    warp = tid >> 5;
    nwarps = blockDim.x >> 5;
    initialize_layers();
#ifdef EXP_SECTION_CLOCKS
    if (lane == 0)
        total_begin = clock64();
#endif
    extern __shared__ float4 shared_vectors[];
    const SharedViews memory = bind_shared(cell, split_part, (float *)shared_vectors);
    if constexpr (TransportPolicy::fast_first && phase == 2) {
        // Query rays write their own global row and need no cell reduction.
        for (int64_t ray = cell_off[cell] + warp; ray < cell_off[cell + 1]; ray += nwarps)
            trace_fast_first_ray(cell, ray, 0);
        return;
    }
    initialize_outputs(cell, memory);
    if constexpr (TransportPolicy::split_rays)
        trace_queued_rays(memory);
    else
        trace_cell_rays(cell, split_part, memory);
    finish_cell(cell, split_part, memory);
#ifdef EXP_SECTION_CLOCKS
    if (lane == 0) {
        section_cycles[7] = clock64() - total_begin;
        int64_t slot = (((int64_t)cell * (FW / TW) + (int)blockIdx.y) * nwarps + warp) * 8;
        for (int k = 0; k < 8; k++)
            section_clocks[slot + k] = section_cycles[k];
    }
#endif
}

// Entry point sos_fused, section 18.
//   Compiled when: LUT_ONLY undefined
//   Its section uses names of sections: 1 3 4 7 11 12 16 17
extern "C" __global__ void SOS_LAUNCH_BOUNDS sos_fused(
    int cells, int nh, int nc, int nq, int nsh, int nsx, int first_arg, int phase_arg,
    int boundary_arg, const int64_t *cell_off, const float *starts, const float *targets,
    const float *dirs, const float *weights, const uint32_t *edge_off, const PathEdge *edges,
    const uint16_t *lower, const int32_t *end_j, const float *end_f, const float *end_col,
    const uint8_t *hits, const float *gu, const float *gw, const float *aa, const float *bb,
    const float *dd, const float *h, const float *chi, const float *hr, const float *ha,
    const float *ext, const float *asca, const float *sun_h, const float *sun_col, const float *gm,
    const int64_t *goff, const float *gdir, const float *gval, float height, float aerosol_g,
    float mix, float albedo, const float *src, const float *boundary, float *moments,
    float *flux,
    float *query
#ifdef SINV
    // Explicit allocation pointers are part of the launch ABI.
    ,
    float *slim_aero, int2 *vp_records, float *slim_dump
#endif
    ,
    const float *src_sh
#ifdef STRATO
    ,
    const float *st_ext, const float *st_sca, const float *st_chi, const float *st_density,
    const float *st_sun_col, const float *st_end_col, float st_center, float st_sigma, float st_norm
#endif
    ,
    const float *profile_table, int profile_mask, float air_surface, float *moment_error,
    const RayGeometry *ray_geometry
#ifdef LPT_ACTIVE
    ,
    const int *cell_order
#ifdef SPLIT_ACTIVE
    ,
    float *split_scratch, ProjectionSum *split_flux,
    int *split_count
#endif
#endif
        SECTION_PARAM
#ifdef FL_SPLIT_ON
    ,
    float *ray_rads, int *ray_sync
#endif
) {
    Transport<Sample> transport;
    transport.cells = cells;
    transport.nh = nh;
    transport.nc = nc;
    transport.nq = nq;
    transport.nsh = nsh;
    transport.nsx = nsx;
    transport.first_arg = first_arg;
    transport.phase_arg = phase_arg;
    transport.boundary_arg = boundary_arg;
    transport.cell_off = cell_off;
    transport.starts = starts;
    transport.targets = targets;
    transport.dirs = dirs;
    transport.weights = weights;
    transport.edge_off = edge_off;
    transport.edges = edges;
    transport.ray_geometry = ray_geometry;
    transport.lower = lower;
    transport.end_j = end_j;
    transport.end_f = end_f;
    transport.end_col = end_col;
    transport.hits = hits;
    transport.gu = gu;
    transport.gw = gw;
    transport.aa = aa;
    transport.bb = bb;
    transport.dd = dd;
    transport.h = h;
    transport.chi = chi;
    transport.hr = hr;
    transport.ha = ha;
    transport.ext = ext;
    transport.asca = asca;
    transport.sun_h = sun_h;
    transport.sun_col = sun_col;
    transport.gm = gm;
    transport.goff = goff;
    transport.gdir = gdir;
    transport.gval = gval;
    transport.height = height;
    transport.aerosol_g = aerosol_g;
    transport.mix = mix;
    transport.albedo = albedo;
    transport.src = src;
    transport.boundary = boundary;
    transport.moments = moments;
    transport.moment_error = moment_error;
    transport.flux = flux;
    transport.query = query;
#ifdef SINV
    transport.slim_aero = slim_aero;
    transport.vp_records = vp_records;
    transport.slim_dump = slim_dump;
#endif
    transport.src_sh = src_sh;
#ifdef STRATO
    transport.st_ext = st_ext;
    transport.st_sca = st_sca;
    transport.st_chi = st_chi;
    transport.st_density = st_density;
    transport.st_sun_col = st_sun_col;
    transport.st_end_col = st_end_col;
    transport.st_center = st_center;
    transport.st_sigma = st_sigma;
    transport.st_norm = st_norm;
#endif
    transport.profile_table = profile_table;
    transport.profile_mask = profile_mask;
    transport.air_surface = air_surface;
#ifdef LPT_ACTIVE
    transport.cell_order = cell_order;
#ifdef SPLIT_ACTIVE
    transport.split_scratch = split_scratch;
    transport.split_flux = split_flux;
    transport.split_count = split_count;
#endif
#endif
#ifdef EXP_SECTION_CLOCKS
    transport.section_clocks = section_clocks;
#endif
#ifdef FL_SPLIT_ON
    transport.ray_rads = ray_rads;
    transport.ray_sync = ray_sync;
#endif
    transport.run();
}
#endif // !LUT_ONLY
