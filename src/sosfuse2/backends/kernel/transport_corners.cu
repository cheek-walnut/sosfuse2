// ---- Corner shading and cache reuse ----
// Read the sample accessors in sample_views.cu and the SH reductions in quadrature.cu.
// The tags identify the previous four cells. di and dj measure grid offsets from the first one.
// Compare reuse_corners in numpy_harmonics.py and _warm_source in numpy_reference.py.

#ifndef LUT_ONLY

// Copy overlapping corners before writing fresh contractions. Fixed template
// indexes keep the Fourier rows eligible for register promotion. The fast
// cache can omit a thin layer, so its source tag must also match the new cell.
template <class Record>
template <int Dst, int Src, class View>
__device__ __forceinline__ void
Transport<Record>::reuse_neighbor(RayState &r, const View &view) const {
    if constexpr (TransportPolicy::fast_warm) {
        const int target = view.cell(Dst);
        if (r.tags[Src] != target)
            return;
#pragma unroll
        for (int w = 0; w < TW; ++w)
            r.cache[Dst][w] = r.cache[Src][w];
        if constexpr (SH_L == 32) {
            if (lane == 0) {
#pragma unroll
                for (int w = 0; w < TW; ++w)
                    warm_c32[Dst * TW + w] = warm_c32[Src * TW + w];
            }
        }
        r.tags[Dst] = target;
    } else {
        reuse_corner<Dst, Src>(samples[warp], r.cache, r.scache, r.tags, lane);
    }
}

template <class Record>
template <class View>
__device__ __forceinline__ void
Transport<Record>::reuse_neighbors(RayState &r, const View &view) const {
    const int cell = view.cell(0), previous = r.tags[0];
    if (previous < 0 || previous == cell)
        return;
    const int di = cell / nc - previous / nc, dj = cell % nc - previous % nc;
    if (di == 0 && dj == 1) {
        reuse_neighbor<0, 1>(r, view);
        reuse_neighbor<2, 3>(r, view);
    } else if (di == 0 && dj == -1) {
        reuse_neighbor<1, 0>(r, view);
        reuse_neighbor<3, 2>(r, view);
    } else if (di == 1 && dj == 0) {
        reuse_neighbor<0, 2>(r, view);
        reuse_neighbor<1, 3>(r, view);
    } else if (di == -1 && dj == 0) {
        reuse_neighbor<2, 0>(r, view);
        reuse_neighbor<3, 1>(r, view);
    } else if (di == 1 && dj == 1) {
        reuse_neighbor<0, 3>(r, view);
    } else if (di == 1 && dj == -1) {
        reuse_neighbor<1, 2>(r, view);
    } else if (di == -1 && dj == 1) {
        reuse_neighbor<2, 1>(r, view);
    } else if (di == -1 && dj == -1) {
        reuse_neighbor<3, 0>(r, view);
    }
}

// Both warm paths accumulate the same tensor and its log-trace moments.
// First light adds its ground tensor to the direct source in shared memory.
template <class Record>
template <class View>
__device__ __forceinline__ void
Transport<Record>::add_corner(RayState &r, const View &view, int corner, int w, const float *rm,
                              float density, float aero, float strato) const {
    const float sw = view.weight(corner);
    const float tr = (rm[0] + rm[1]) + rm[2];
    float diagonal[3];
#pragma unroll
    for (int k = 0; k < (phase == 1 ? 3 : 4); ++k) {
        const float projector = TransportPolicy::warm ? r.pu_r[k] : frame->pu[k];
        float tensor = density * (mix * view.rotate(k, rm) + ((1.f - mix) / 3.f * tr) * projector);
        tensor += (aero * projector) / 2.f;
        if constexpr (TransportPolicy::warm && TransportPolicy::strato && !TransportPolicy::fast_warm)
            tensor += (strato * projector) / 2.f;
        if constexpr (TransportPolicy::warm)
            r.lane_val[k] += sw * tensor;
        else
            samples[warp].val[w][k] += sw * tensor;
        if (k < 3)
            diagonal[k] = tensor;
    }
    if constexpr (TransportPolicy::warm) {
        // Non-normal traces stay in the linear interpolation only.
        const float trace = (diagonal[0] + diagonal[1]) + diagonal[2];
        const bool good = trace >= TRACE_MIN;
        r.lane_log += good ? sw * logf(trace) : 0.f;
        r.lane_wg += good ? sw : 0.f;
        r.lane_am += good ? sw * trace : 0.f;
    }
}

// Fast warm transport reads a single SH plane with the density already
// folded in when both aerosol layers are present.
template <class Record>
template <class View>
__device__ __forceinline__ void
Transport<Record>::shade_warm_corners(RayState &r, const SampleLane &owner, const View &view) const {
    const auto active = [&](int ir) {
        return !TransportPolicy::thin_layers || live_a.contains(ir) ||
               (ProfilePolicy::strato && live_s.contains(ir));
    };
    if (active(view.ir()) || active(view.ir() + 1)) {
        if (lane == 0) {
            const float cp = view.sample.cp;
            warm_cm[0] = 1.f;
            warm_cm[1] = cp;
            for (int m = 2; m <= SH_L; ++m)
                warm_cm[m] = (2.f * cp) * warm_cm[m - 1] - warm_cm[m - 2];
        }
        __syncwarp();
    }
#pragma unroll
    for (int corner = 0; corner < 4; ++corner) {
        const int cell = view.cell(corner), ir = view.ir() + corner / 2;
        const bool live = active(ir);
        float aero = 0.f;
        if (live) {
            if (r.tags[corner] != cell)
                contract_corner_paired(r.cache, warm_c32, r.tags, r.y, src_sh, lane, corner, cell);
            aero = reduce_scatter_corner_ptr(
                r.cache, warm_c32 ? warm_c32 + corner * TW : nullptr, warm_cm, corner, lane);
        }
        if (owner.active) {
            float rm[4];
#pragma unroll
            for (int k = 0; k < 4; ++k)
                rm[k] = src[((int64_t)cell * TransportPolicy::source_rows + k) * FW + GW(owner.wave)];
#ifdef LAYERED_AIR
            const float density = view.sample.prof[0];
#else
            const float density = support_value(view.height(), hr[ir], true);
#endif
            if (live)
                aero = support_value(view.height(), TransportPolicy::combined_sh ? aero : aero * ha[ir], false);
            add_corner(r, view, corner, owner.wave, rm, density, aero, 0.f);
        }
        __syncwarp();
    }
}

// Keep the wave index constant inside the unrolled loop so only a lane's
// selected result escapes, while every lane participates in every shuffle.
__device__ __forceinline__ float reduce_corner_wave(const float *cm, float cached, const float &order32,
                                                   int lane) {
    float value = cm[lane] * cached;
    if (lane == 0)
        value += cm[32] * order32;
    for (int stride = 16; stride; stride >>= 1)
        value += __shfl_down_sync(0xffffffffu, value, stride);
    return __shfl_sync(0xffffffffu, value, 0);
}

template <class Record>
__device__ __forceinline__ float2
Transport<Record>::corner_aerosol(RayState &r, int corner, int cell, int ir) const {
    Record &s = samples[warp];
    const bool low = !TransportPolicy::thin_layers || live_a.contains(ir);
    const bool high = !TransportPolicy::thin_layers || live_s.contains(ir);
    if (r.tags[corner] != cell)
        contract_corner(s, r.cache, r.scache, r.tags, r.y, src_sh, lane, corner, cell,
                        nh * nc, low, high);
    float2 result{};
    if constexpr (TransportPolicy::reduce_scatter) {
        if (low || (TransportPolicy::combined_sh && high))
            result.x = reduce_scatter_corner(r.cache, s.c32, s.cm, corner, lane);
        if constexpr (TransportPolicy::strato && !TransportPolicy::combined_sh) {
            if (high)
                result.y = reduce_scatter_corner(r.scache, s.st_c32, s.cm, corner, lane);
        }
    } else {
#pragma unroll
        for (int w = 0; w < TW; ++w) {
            const float a = reduce_corner_wave(s.cm, r.cache[corner][w], s.c32[corner][w], lane);
            if (lane == w)
                result.x = a;
            if constexpr (TransportPolicy::strato) {
                const float b = reduce_corner_wave(s.cm, r.scache[corner][w], s.st_c32[corner][w], lane);
                if (lane == w)
                    result.y = b;
            }
        }
    }
    return result;
}

template <class Record>
template <class View>
__device__ __forceinline__ void
Transport<Record>::shade_corners(RayState &r, SampleScratch &scratch, int64_t ray, uint32_t seg,
                                 int step, const SampleLane &owner, const View &view) {
    if constexpr (TransportPolicy::warm && !TransportPolicy::no_sh)
        reuse_neighbors(r, view);
    if constexpr (TransportPolicy::fast_warm) {
        shade_warm_corners(r, owner, view);
        return;
    }

    const int w = owner.wave;
    if constexpr (TransportPolicy::preload) {
        if (owner.active) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                scratch.air[i] = hr[view.ir() + i];
                scratch.strato[i] = st_density[view.ir() + i];
            }
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                scratch.aero[c] = aerosol_record(seg, ray, owner.sample, c)[w];
                const int64_t cell = view.cell(c);
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    scratch.rm[c][k] = src[(cell * SRC_ROWS_ST + k) * FW + GW(w)];
            }
            if (sinv_mode == 2)
                scratch.column.preload_from(column_record(seg, ray, owner.sample));
        }
    }
#pragma unroll
    for (int corner = 0; corner < 4; ++corner) {
        const int cell = view.cell(corner), ir = view.ir() + corner / 2;
        float2 aerosol{};
        if constexpr (TransportPolicy::warm && !TransportPolicy::no_sh)
            aerosol = corner_aerosol(r, corner, cell, ir);
        if constexpr (TransportPolicy::column_records && TransportPolicy::warm) {
            if constexpr (TransportPolicy::consumer) {
                if constexpr (TransportPolicy::preload)
                    aerosol.x = owner.active ? scratch.aero[corner] : 0.f;
                else if (lane < TW)
                    aerosol.x = aerosol_record(seg, ray, step, corner)[lane];
            } else if (TransportPolicy::producer && lane < TW) {
                aerosol_record(seg, ray, step, corner)[lane] = aerosol.x;
            }
        }
        if (owner.active && !TransportPolicy::no_output) {
            float rm[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                if constexpr (first)
                    rm[k] = gm[((int64_t)cell * 4 + k) * FW + GW(w)];
                else if constexpr (TransportPolicy::preload)
                    rm[k] = scratch.rm[corner][k];
                else
                    rm[k] = src[((int64_t)cell * TransportPolicy::source_rows + k) * FW + GW(w)];
            }
            float density;
            if constexpr (first) {
                density = samples[warp].prof[0];
            } else {
                const float air = TransportPolicy::preload ? scratch.air[corner / 2] : hr[ir];
                density = support_value(view.height(), air, true);
                if constexpr (!TransportPolicy::combined_sh)
                    aerosol.x *= ha[ir];
                aerosol.x = support_value(view.height(), aerosol.x, false);
                if constexpr (TransportPolicy::strato) {
                    aerosol.y *= TransportPolicy::preload ? scratch.strato[corner / 2] : st_density[ir];
                    aerosol.y = support_value(view.height(), aerosol.y, false);
                }
            }
            add_corner(r, view, corner, w, rm, density, aerosol.x, aerosol.y);
        }
        // Protect lane-zero order-32 copies and publish the updated source.
        __syncwarp();
    }
}

#endif // !LUT_ONLY
