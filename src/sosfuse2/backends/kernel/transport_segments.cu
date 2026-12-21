// ---- Segment integration and sample accumulation ----
// Follow integrate_segments into consume_sample and attenuate_sample.
// Read optical_depth.cu for panel integration and transport.cu for the persistent ray state.
// Compare SimpsonPrefix and _transport in numpy_reference.py.

#ifndef LUT_ONLY

// KSPLIT first records one column per unit-basis wave. The consumer can
// preload those columns while shading, then contract with the ray's extinction.
template <class Record>
__device__ __forceinline__ float
Transport<Record>::column_depth(const RayState &r, const SampleScratch &scratch, int64_t ray,
                                 uint32_t seg, int step, int w, float depth) {
    if (sinv_mode == 1) {
        column_record(seg, ray, step).write_basis(w, depth);
        // The visitor producer also needs the source cell and the azimuth cosine.
        if constexpr (TransportPolicy::record) {
            if (w == 0 && vp_records) {
                const Record &s = samples[warp];
                vp_records[(int64_t)(seg - ray) * nq + step] = make_int2(s.cell[0], __float_as_int(s.cm[1]));
            }
        }
    }
    if (sinv_mode != 2)
        return depth;
    constexpr bool cached = TransportPolicy::preload;
    const ColumnRecord &record = cached ? scratch.column : column_record(seg, ray, step);
    float total = 0.f;
    for (int k = 0; k < NCOMP; ++k)
        total += record.component(k) * (cached ? r.ray_ext[k] : ext[k * FW + GW(w)]);
    total += record.stratosphere() * (cached ? r.ray_st_ext : st_ext[GW(w)]);
    return total;
}

// Advance the Simpson prefix to this node or read recorded columns. A paired
// consumer needs every lane for the final shuffle, including an absent odd node.
template <class Record>
template <class View>
__device__ __forceinline__ void
Transport<Record>::attenuate_sample(RayState &r, SampleScratch &scratch, int64_t ray,
                                    uint32_t seg, int step, int step0, const PathSegment &path,
                                    const NodeWeights &node, const SampleLane &ownership,
                                    const View &view) {
    const float sample_ds = view.sample.ds;
    if constexpr (TransportPolicy::fast_warm) {
        const int bi = step - step0;
        float mp[NCOMP];
#pragma unroll
        for (int k = 0; k < NCOMP; ++k)
            mp[k] = __shfl_sync(0xffffffffu, r.lane_mp[k], bi);
        const float mp_st = __shfl_sync(0xffffffffu, r.lane_mp_st, bi);
        const float dt6 = __shfl_sync(0xffffffffu, r.lane_dt, bi);
        if (ownership.active) {
            const int w = ownership.wave;
            const bool ok = r.lane_wg > 0.f && r.lane_am >= TRACE_MIN;
            const float lane_scale =
                ok ? expf(r.lane_log - r.lane_wg * logf(r.lane_am / r.lane_wg)) : 1.f;
            float pt_st = 0.f;
#ifdef STRATO
            pt_st = view.sample.st_prof;
#endif
            const float bk = extinction_at(view.sample.prof, pt_st, optics, GW(w));
            const float bm = extinction_at(mp, mp_st, optics, GW(w));
            r.sp_acc += dt6 * ((r.sp_b + bk) + 4.f * bm);
            r.sp_b = bk;
            const float mid = (r.tau_lane - r.tc_lane) + r.sp_acc;
            const float lane_att = sample_ds * expf(-mid);
#pragma unroll
            for (int k = 0; k < 4; k++) {
                if (k == 3 && phase == 1)
                    continue;
                kah(r.lane_rad[k], r.lane_rc[k], (r.lane_val[k] * lane_scale) * lane_att);
            }
        }
        return;
    }

    if (ownership.active && !TransportPolicy::producer) {
        const int w = ownership.wave;
        Record &s = samples[warp];
        if (sinv_mode != 2) {
            float st = 0.f;
            if constexpr (TransportPolicy::strato)
                st = s.st_prof;
            const float tk = path.node(node.u);
            const float bk = extinction_at(s.prof, st, optics, GW(w));
            r.sp_acc += simpson_piece(path, r.sp_t, tk, r.sp_b, bk, optics, GW(w));
            r.sp_t = tk;
            r.sp_b = bk;
        }
        float depth = (r.tau_lane - r.tc_lane) + r.sp_acc;
        if constexpr (TransportPolicy::warm) {
            if constexpr (TransportPolicy::column_records)
                depth = column_depth(r, scratch, ray, seg, step, w, depth);
            if constexpr (!TransportPolicy::record) {
                const bool ok = r.lane_wg > 0.f && r.lane_am >= TRACE_MIN;
                const float scale = ok ? expf(r.lane_log - r.lane_wg * logf(r.lane_am / r.lane_wg)) : 1.f;
                const float att = sample_ds * expf(-depth);
#pragma unroll
                for (int k = 0; k < (phase == 1 ? 3 : 4); ++k) {
                    const float value = (r.lane_val[k] * scale) * att;
                    if constexpr (TransportPolicy::slim_rays)
                        scratch.paired[k] = value;
                    else
                        kah(r.lane_rad[k], r.lane_rc[k], value);
                }
            }
        } else {
            s.att[w] = sample_ds * expf(-depth);
        }
    }
    if constexpr (TransportPolicy::slim_rays)
        accumulate_pair<phase == 1 ? 3 : 4>(lane, ownership, scratch.paired, r.lane_rad, r.lane_rc);
}

template <class Record>
template <class View>
__device__ __forceinline__ void
Transport<Record>::consume_sample(RayState &r, int64_t ray, uint32_t seg, int step, int step0,
                                  const PathSegment &path, const NodeWeights &node,
                                  const SampleLane &ownership, const View &view) {
    SampleScratch scratch;
    if constexpr (TransportPolicy::fast_warm) {
        initialize_source(r, ownership);
        shade_corners(r, scratch, ray, seg, step, ownership, view);
        attenuate_sample(r, scratch, ray, seg, step, step0, path, node, ownership, view);
    } else {
        Record &s = samples[warp];
        SECTION_SYNC(__syncwarp());
        SECTION_BEGIN_IF(first)
        first_light_ground(s, r.y);
        SECTION_END_IF(1, first)
        if constexpr (TransportPolicy::warm || TransportPolicy::strato) {
            // Includes lane-0 STRATO/scalar ground writes before other lanes read.
            SECTION_SYNC(__syncwarp());
        }
        SECTION_BEGIN()
        initialize_source(r, ownership);
        SECTION_END(3)
        SECTION_SYNC(__syncwarp());
        SECTION_BEGIN()
        shade_corners(r, scratch, ray, seg, step, ownership, view);
        SECTION_END(3)
        SECTION_SYNC(__syncwarp());
        SECTION_BEGIN()
        attenuate_sample(r, scratch, ray, seg, step, step0, path, node, ownership, view);
        SECTION_END(4)
        if constexpr (!TransportPolicy::warm) {
            SECTION_SYNC(__syncwarp());
            if (lane < (phase == 1 ? 3 : 4)) {
#pragma unroll
                for (int w = 0; w < TW; w++) {
                    kah(r.rad[4 * w + lane], r.rc[4 * w + lane], s.val[w][lane] * s.att[w]);
                }
            }
            SECTION_SYNC(__syncwarp());
        }
    }
}

// One geometry lane stages each node. Keep midpoint profiles in lane
// registers until the wavelength lanes request them in attenuate_sample.
template <class Record>
__device__ __forceinline__ void
Transport<Record>::integrate_warm_batch(RayState &r, int64_t ray, uint32_t seg, const PathSegment &path,
                                        int step0, int nb, float end_beta) {
    __syncwarp();  // every lane has finished reading the previous batch of pts
    const NodeWeights node =
        quadrature_node(step0 + lane, nq, lane < nb, gu, gw, r.gu_l, r.gw_l);
    float tk = 0.f;
    if (lane < nb)
        tk = point_warm(pts[lane], r.p, r.d, r.B, frame->dl, r.global_st,
                        path, node.u, node.w, h, nh, chi, nc, profile);
    const bool is_last = step0 + nb == nq;
    const auto panel = panel_bounds(path, lane, nb, is_last, tk, r.sp_t);
    if (panel.active) {
        profile_at(path.height(panel.midpoint()), profile, r.lane_mp, r.lane_mp_st);
        r.lane_dt = path.width(panel.left, panel.right) / 6.f;
    }
    r.sp_t = __shfl_sync(0xffffffffu, tk, nb - 1);
    __syncwarp();
    for (int step = step0; step < step0 + nb; step++) {
        const auto ownership = SampleLane::for_step(lane, step, step0 + nb);
        auto view = sample_view(pts, nullptr, step0, ownership.sample);
        consume_sample(r, ray, seg, step, step0, path, node, ownership, view);
    }
    if (is_last) {
        float mp_end[NCOMP];
#pragma unroll
        for (int k = 0; k < NCOMP; ++k)
            mp_end[k] = __shfl_sync(0xffffffffu, r.lane_mp[k], nb);
        const float mp_end_st = __shfl_sync(0xffffffffu, r.lane_mp_st, nb);
        const float dt6_end = __shfl_sync(0xffffffffu, r.lane_dt, nb);
        if (lane < TW) {
            const float bm_end = extinction_at(mp_end, mp_end_st, optics, GW(lane));
            r.sp_acc += dt6_end * ((r.sp_b + end_beta) + 4.f * bm_end);
            kah(r.tau_lane, r.tc_lane, r.sp_acc);
        }
    }
}

// Each piece restarts Simpson at its own left endpoint. Ray optical depth
// and Fourier caches persist across pieces, including skipped stored edges.
template <class Record>
__device__ __forceinline__ void
Transport<Record>::integrate_piece(RayState &r, int64_t ray, uint32_t seg, const PathSegment &path) {
    r.sp_t = path.start();
    r.sp_acc = 0.f;
    if constexpr (TransportPolicy::fast_warm) {
        const auto ends = endpoint_profiles(path, profile, lane);
        float end_beta = 0.f;
        if (lane < TW) {
            r.sp_b = extinction_at(ends.start, ends.start_st, optics, GW(lane));
            end_beta = extinction_at(ends.end, ends.end_st, optics, GW(lane));
        }
        constexpr int capacity = TransportPolicy::batch_size;
        for (int step0 = 0; step0 < nq; step0 += capacity)
            integrate_warm_batch(r, ray, seg, path, step0, min(capacity, nq - step0), end_beta);
    } else {
        const bool integrate_depth = lane < TW && !TransportPolicy::producer && sinv_mode != 2;
        if (integrate_depth)
            r.sp_b = beta_at(path, r.sp_t, optics, GW(lane));
        constexpr int capacity = TransportPolicy::batched_points ? TransportPolicy::batch_size : 1;
        for (int step0 = 0; step0 < nq; step0 += capacity) {
            const int nb = min(capacity, nq - step0);
            if constexpr (TransportPolicy::batched_points) {
                // All lanes shuffle before the active lanes evaluate their records.
                const NodeWeights node =
                    quadrature_node(step0 + lane, nq, lane < nb, gu, gw, r.gu_l, r.gw_l);
                if (lane < nb)
                    evaluate_point(pts[lane], r.p, r.d, r.B, frame->dl, r.global_st, path,
                                   node.u, node.w, h, nh, chi, nc, profile, sun_h, nsh, sun_col,
                                   nsx, first, st_sun_col);
                __syncwarp();
            }
            for (int step = step0; step < step0 + nb; step += TransportPolicy::sample_stride) {
                SECTION_BEGIN()
                const auto ownership = SampleLane::for_step(lane, step, step0 + nb);
                auto view = sample_view(pts, samples + warp, step0, ownership.sample);
                const NodeWeights node = quadrature_node(
                    step, nq, true, gu, gw, r.gu_l, r.gw_l);
                if constexpr (!TransportPolicy::batched_points) {
                    if (lane == 0)
                        evaluate_point(samples[warp], r.p, r.d, r.B, frame->dl,
                                       r.global_st, path, node.u, node.w, h, nh,
                                       chi, nc, profile, sun_h, nsh, sun_col, nsx, first,
                                       st_sun_col);
                }
                SECTION_END(0)
                consume_sample(r, ray, seg, step, step0, path, node, ownership, view);
            }
        }
        if (integrate_depth) {
            const float end = path.end();
            const float end_beta = beta_at(path, end, optics, GW(lane));
            r.sp_acc += simpson_piece(path, r.sp_t, end, r.sp_b, end_beta, optics, GW(lane));
            kah(r.tau_lane, r.tc_lane, r.sp_acc);
        }
    }
}

template <class Record>
__device__ __forceinline__ void
Transport<Record>::integrate_segments(RayState &r, int64_t ray) {
    const RaySegments segments{r.p, r.d, ray_geometry[ray], edges, edge_off[ray], edge_off[ray + 1], lower + ray};
    segments.visit(profile, first, lane, [&](uint32_t seg, const PathSegment &path) {
#ifdef LAYERED_AIR
        optics.profile = profile;
#endif
        integrate_piece(r, ray, seg, path);
    });
}

#endif // !LUT_ONLY
