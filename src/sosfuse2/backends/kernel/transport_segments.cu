// ---- Segment integration and sample accumulation ----
// Follow integrate_segments into consume_sample and attenuate_sample.
// Read optical_depth.cu for panel integration and transport.cu for the persistent ray state.
// Compare SimpsonPrefix and _transport in numpy_reference.py.

#ifndef LUT_ONLY

// Advance Simpson to this node or read recorded columns, then accumulate in
// the original even/odd order. No lane may leave before the paired shuffle.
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
    } else {
        Record &s = samples[warp];
        if (ownership.active && !PROD_ON) {
            int w = ownership.wave;
            {
                float lane_scale = 1.f;
                if constexpr (TransportPolicy::warm) {
                    const bool ok = r.lane_wg > 0.f && r.lane_am >= TRACE_MIN;
                    lane_scale =
                        ok ? expf(r.lane_log - r.lane_wg * logf(r.lane_am / r.lane_wg)) : 1.f;
                } else {
                    // K_FIRST=1 only; the !first branch never runs.
                    if (!first) {
                        float tr = (s.val[w][0] + s.val[w][1]) + s.val[w][2];
                        float scale = (s.positive & (1u << w)) && tr >= TRACE_MIN
                                          ? expf(s.logs[w]) / fmaxf(tr, TRACE_MIN)
                                          : 1.f;
                        s.logs[w] = scale;
                    } else
                        s.logs[w] = 1.f;
                }
                // Simpson prefix to this node: panel [previous node or
                // a, this node], node extinction from point()'s profile, new
                // midpoint evaluation; replaces the GL-weight prefix
                // mid=(tau-tc)+dt/2, tau+=dt.
                if (sinv_mode != 2) {
                    float pst = 0.f;
                    if constexpr (TransportPolicy::strato)
                        pst = s.st_prof;
                    const float tk = path.node(node.u);
                    const float bk = extinction_at(s.prof, pst, optics, GW(w));
                    r.sp_acc +=
                        simpson_piece(path, r.sp_t, tk, r.sp_b, bk, optics, GW(w));
                    r.sp_t = tk;
                    r.sp_b = bk;
                }
                float mid = (r.tau_lane - r.tc_lane) + r.sp_acc;
                if constexpr (TransportPolicy::warm) {
                    float lane_att = sample_ds * expf(-mid);
                    if constexpr (TransportPolicy::column_records) {
                        if (sinv_mode == 1) {
                            column_record(seg, ray, step).write_basis(w, mid);
                            // KSPLIT=2 (VPROD): vp_records points to the per-point (c0, cp
                            // bits) int2 records (device memory, or mapped pinned host
                            // memory when the device cannot hold them), bundle-global like
                            // the column rows; 0 (KSPLIT=1) writes nothing. c0 = s.cell[0], cp =
                            // s.cm[1] (point()). RECORD variant only (compiled out of
                            // PROD/SLIM and the unsplit kernel).
                            if (REC_ON && w == 0) {
                                if (vp_records)
                                    vp_records[(int64_t)(seg - ray) * nq + step] =
                                        make_int2(s.cell[0], __float_as_int(s.cm[1]));
                            }
                        }
                        if (sinv_mode == 2) {
                            const ColumnRecord &record = TransportPolicy::preload
                                                             ? scratch.column
                                                             : column_record(seg, ray, step);
                            float tq = 0.f;
                            for (int k = 0; k < NCOMP; ++k)
                                tq += record.component(k) *
                                      (TransportPolicy::preload ? r.ray_ext[k] : ext[k * FW + GW(w)]);
                            tq += record.stratosphere() *
                                  (TransportPolicy::preload ? r.ray_st_ext : st_ext[GW(w)]);
                            lane_att = sample_ds * expf(-tq);
                        }
                    }
#pragma unroll
                    for (int k = 0; k < 4; k++) {
                        if (REC_ON)
                            break;
                        if (k == 3 && phase == 1)
                            continue;
                        if constexpr (TransportPolicy::slim_rays) {
                            scratch.paired[k] = (r.lane_val[k] * lane_scale) * lane_att;
                        } else {
                            kah(r.lane_rad[k], r.lane_rc[k],
                                (r.lane_val[k] * lane_scale) * lane_att);
                        }
                    }
                } else {
                    s.att[w] = s.ds * expf(-mid);
                }
            }
        }
        if constexpr (TransportPolicy::slim_rays) {
            // The lower half owns the Kahan state and adds the even sample, then the odd
            // one, per component (the one-step order). Every lane takes part in the shuffle; an absent odd
            // sample adds nothing (no kah(0)).
#pragma unroll
            for (int k = 0; k < 4; k++) {
                if (k == 3 && phase == 1)
                    continue;
                const float v_odd = __shfl_down_sync(0xffffffffu, scratch.paired[k], 16);
                if (lane < TW) {
                    kah(r.lane_rad[k], r.lane_rc[k], scratch.paired[k]);
                    if (ownership.odd)
                        kah(r.lane_rad[k], r.lane_rc[k], v_odd);
                }
            }
        }
    }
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
        attenuate_sample(r, scratch, ray, seg, step, step0, path, node, ownership,
                         view);
    } else {
        Record &s = samples[warp];
        SECTION_SYNC(__syncwarp());
        if (lane == 0) {
            s.positive = (1u << TW) - 1u;
        }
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
        attenuate_sample(r, scratch, ray, seg, step, step0, path, node, ownership,
                         view);
        SECTION_END(4)
        if constexpr (!TransportPolicy::warm) {
            SECTION_SYNC(__syncwarp());
            if (lane < (phase == 1 ? 3 : 4)) {
#pragma unroll
                for (int w = 0; w < TW; w++) {
                    float value = s.val[w][lane] * s.logs[w];
                    kah(r.rad[4 * w + lane], r.rc[4 * w + lane], value * s.att[w]);
                }
            }
            SECTION_SYNC(__syncwarp());
        }
    }
}

// Each segment restarts the one-sided Simpson panel; ray optical depth and
// Fourier caches persist across segments. Batch tails keep the same GL order.
template <class Record>
__device__ __forceinline__ void
Transport<Record>::integrate_segments(RayState &r, int64_t ray) {
#ifdef LAYERED_AIR
    LayerWalk walk(air_layers(sun_h + nsh), r.p, r.d, ray_geometry[ray].pd,
                   ray_geometry[ray].tangent_gap, ray_geometry[ray].shells,
                   ray_geometry[ray].first_piece, first, lane);
#endif
    for (uint32_t seg = edge_off[ray]; seg + 1 < edge_off[ray + 1]; seg++) {
        float length = fabsf(edges[seg].signed_length);
        if (length <= 1e-8f)
            continue;
        bool low = (lower[ray] >> (seg - edge_off[ray])) & 1;
#ifdef LAYERED_AIR
        bool last_stored = true;
        for (uint32_t later = seg + 1; later + 1 < edge_off[ray + 1]; later++)
            last_stored = last_stored && fabsf(edges[later].signed_length) <= 1e-8f;
        float piece_from, piece_length;
        int shell;
        while (walk.next(edges[seg + 1].t, last_stored, piece_from, piece_length, shell, low)) {
        profile.layer_air = optics.profile.layer_air = walk.layers.air[shell];
        profile.layer_absorption = optics.profile.layer_absorption =
            walk.layers.absorption ? walk.layers.absorption[shell] : -1.f;
        const PathSegment path = {low ? piece_from : piece_from + piece_length, piece_length,
                                  r.p[3], r.p[4], ray_geometry[ray], low,
                                  edges[seg].signed_length < 0.f};
#else
        const PathSegment path = path_segment(r.p, ray_geometry[ray], edges + seg, low);
#endif
        // Simpson prefix: beta(a) is evaluated anew for every segment (never carried over a
        // skipped b-a<=1e-8 segment).
        r.sp_t = path.start();
        r.sp_acc = 0.f;
        float seg_be = 0.f;
        if constexpr (TransportPolicy::fast_warm) {
            float end_p[NCOMP] = {}, end_st = 0.f;
            if (lane < 2) {
                const float sh = path.height(lane == 0 ? path.start() : path.end());
                profile_at(sh, profile, end_p, end_st);
            }
            float pa[NCOMP], pb[NCOMP];
#pragma unroll
            for (int k = 0; k < NCOMP; ++k) {
                pa[k] = __shfl_sync(0xffffffffu, end_p[k], 0);
                pb[k] = __shfl_sync(0xffffffffu, end_p[k], 1);
            }
            const float pa_st = __shfl_sync(0xffffffffu, end_st, 0);
            const float pb_st = __shfl_sync(0xffffffffu, end_st, 1);
            if (lane < TW) {
                r.sp_b = extinction_at(pa, pa_st, optics, GW(lane));
                seg_be = extinction_at(pb, pb_st, optics, GW(lane));
            }
        } else if (lane < TW && !PROD_ON && sinv_mode != 2) {
            r.sp_b = beta_at(path, r.sp_t, optics, GW(lane));
        }
        constexpr int capacity =
            TransportPolicy::batched_points ? TransportPolicy::batch_size : 1;
        for (int step0 = 0; step0 < nq; step0 += capacity) {
            const int nb = min(capacity, nq - step0);
            if constexpr (TransportPolicy::fast_warm) {
                __syncwarp();  // every lane has finished reading the previous batch of pts
                const NodeWeights node =
                    quadrature_node(step0 + lane, nq, lane < nb, gu, gw, r.gu_l, r.gw_l);
                float tk = 0.f;
                if (lane < nb)
                    tk = point_warm(pts[lane], r.p, r.d, r.B, r.dl, r.global_st,
                                    path, node.u, node.w, h, nh, chi, nc, profile);
                const bool is_last = (step0 + nb == nq);
                float prev_t = __shfl_up_sync(0xffffffffu, tk, 1);
                if (lane == 0)
                    prev_t = r.sp_t;
                float curr_t = tk;
                if (is_last && lane == nb)
                    curr_t = path.end();
                const int n_panels = nb + (is_last ? 1 : 0);
                if (lane < n_panels) {
                    const float tm = (prev_t + curr_t) * .5f;
                    profile_at(path.height(tm), profile,
                               r.lane_mp, r.lane_mp_st);
                    r.lane_dt = path.width(prev_t, curr_t) / 6.f;
                }
                r.sp_t = __shfl_sync(0xffffffffu, tk, nb - 1);
                __syncwarp();
                for (int step = step0; step < step0 + nb; step++) {
                    const SampleLane ownership(lane, step, step0 + nb);
                    auto view = sample_view(pts, nullptr, step0, ownership.sample);
                    consume_sample(r, ray, seg, step, step0, path, node, ownership,
                                   view);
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
                        r.sp_acc += dt6_end * ((r.sp_b + seg_be) + 4.f * bm_end);
                        kah(r.tau_lane, r.tc_lane, r.sp_acc);
                    }
                }
            } else {
            if constexpr (TransportPolicy::batched_points) {
                // All lanes shuffle before the active lanes evaluate their records.
                const NodeWeights node =
                    quadrature_node(step0 + lane, nq, lane < nb, gu, gw, r.gu_l, r.gw_l);
                if (lane < nb)
                    evaluate_point(pts[lane], r.p, r.d, r.B, r.dl, r.global_st, path, node.u, node.w, h, nh, chi, nc, profile, sun_h,
                                   nsh, sun_col, nsx, first, st_sun_col);
                __syncwarp();
            }
            for (int step = step0; step < step0 + nb; step += TransportPolicy::sample_stride) {
                SECTION_BEGIN()
                const SampleLane ownership(lane, step, step0 + nb);
                auto view = sample_view(pts, samples + warp, step0, ownership.sample);
                const NodeWeights node = quadrature_node(
                    step, nq, true, gu, gw, r.gu_l, r.gw_l);
                if constexpr (!TransportPolicy::batched_points) {
                    if (lane == 0)
                        evaluate_point(samples[warp], r.p, r.d, r.B, r.dl,
                                       r.global_st, path, node.u, node.w, h, nh,
                                       chi, nc, profile, sun_h, nsh, sun_col, nsx, first,
                                       st_sun_col);
                }
                SECTION_END(0)
                consume_sample(r, ray, seg, step, step0, path, node, ownership,
                               view);
            }
            }
        }
        // Simpson end piece to b (beta(b) anew), then the segment sum into tau (Kahan), as
        // numpy_reference.py SimpsonPrefix.finish.
        if constexpr (!TransportPolicy::fast_warm) {
            if (lane < TW && !PROD_ON && sinv_mode != 2) {
                const float te = path.end();
                const float be =
                    beta_at(path, te, optics, GW(lane));
                r.sp_acc +=
                    simpson_piece(path, r.sp_t, te, r.sp_b, be, optics, GW(lane));
                kah(r.tau_lane, r.tc_lane, r.sp_acc);
            }
        }
#ifdef LAYERED_AIR
        }
#endif
    }
}
#endif // !LUT_ONLY
