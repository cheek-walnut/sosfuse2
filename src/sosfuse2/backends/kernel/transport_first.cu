// ---- Fast first-light integration ----
// Read point_first in geometry.cu and the ground interpolation helpers in direction_tables.cu.
// A warp shares a batch of points across wavelength lanes and writes one ray.
// Compare sample, SimpsonPrefix and _transport in numpy_reference.py.

#ifndef LUT_ONLY

template <class Record>
__device__ __forceinline__ void
Transport<Record>::trace_fast_first_ray(int cell, int64_t ray, int64_t ray_lo) {
    const float *p = starts + 5 * (int64_t)cell, *target = targets + 9 * cell, *d = dirs + 3 * ray;
    float *dl = ray_constants + 1;
    float *pu = ray_constants + 4;
    float *se = ray_constants + 8;
    float *direct = ray_constants + 11;
    // Share the ray frame before wavelength lanes evaluate phase and extinction.
    if (lane == 0) {
        for (int k = 0; k < 9; ++k)
            fB[k] = target[k];
        for (int j = 0; j < 3; ++j) {
            float x = 0.f;
            for (int k = 0; k < 3; ++k)
                x += target[3 * k + j] * d[k];
            dl[j] = (float)x;
        }
        pu[0] = 1.f - dl[0] * dl[0];
        pu[1] = 1.f - dl[1] * dl[1];
        pu[2] = 1.f - dl[2] * dl[2];
        pu[3] = -dl[0] * dl[2];
        float sun_dot = (dl[0] * fB[6] + dl[1] * fB[7]) + dl[2] * fB[8];
        for (int k = 0; k < 3; ++k)
            se[k] = fB[6 + k] - dl[k] * sun_dot;
        direct[0] = (pu[0] - se[0] * se[0]) / 2.f;
        direct[1] = (pu[1] - se[1] * se[1]) / 2.f;
        direct[2] = (pu[2] - se[2] * se[2]) / 2.f;
        direct[3] = (pu[3] - se[0] * se[2]) / 2.f;
    }
    __syncwarp();
    const float pu_r[4] = {pu[0], pu[1], pu[2], pu[3]};
    const float dir_r[4] = {direct[0], direct[1], direct[2], direct[3]};
    const float sunphase = hg(d[2], aerosol_g);
    const int half = lane >> 4, w = lane & 15;
    float ray_ext[NCOMP] = {};
    float ray_asca = 0.f;
    float phase_value = sunphase;
#ifdef STRATO
    float ray_st_ext = 0.f, ray_st_sca = 0.f, ray_st_sunphase = 0.f;
#endif
    if (w < TW) {
#pragma unroll
        for (int k = 0; k < NCOMP; ++k)
            ray_ext[k] = ext[k * FW + GW(w)];
        ray_asca = asca[GW(w)];
        if constexpr (TransportPolicy::tropo_mie)
            phase_value = tropo_phase(d[2], GW(w), asca + FW);
#ifdef STRATO
        ray_st_ext = st_ext[GW(w)];
        ray_st_sca = st_sca[GW(w)];
        ray_st_sunphase = mie_phase(d[2], GW(w), st_chi);
#endif
    }
#ifdef HG_TABLE_ON
    const bool use_table = (goff == nullptr);
    const float table_scale = use_table ? (HG_ANGLE_BINS / (float)PI) : 0.f;
#else
    const bool use_table = false;
    const float table_scale = 0.f;
#endif
    const float gu_l = (lane < nq && nq <= 32) ? gu[lane] : 0.f;
    const float gw_l = (lane < nq && nq <= 32) ? gw[lane] : 0.f;
    float lane_rad[4] = {}, lane_rc[4] = {};
    float tau_lane = 0.f, tc_lane = 0.f;
    constexpr int fmp_stride = NCOMP + (ProfilePolicy::strato ? 2 : 1);
    const uint32_t sb = edge_off[ray], se_idx = edge_off[ray + 1];
    // Walk stored segments in ray order. tau_lane and tc_lane hold the compensated optical depth.
    for (uint32_t seg = sb; seg + 1 < se_idx; ++seg) {
        const float length = fabsf(edges[seg].signed_length);
        if (length <= 1e-8f)
            continue;
        const bool low = (lower[ray] >> (seg - sb)) & 1;
        const PathSegment path = path_segment(p, ray_geometry[ray], edges + seg, low);
        float sp_t = path.start();
        float sp_acc = 0.f, sp_b = 0.f, seg_be = 0.f;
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
#ifdef STRATO
        const float pa_st = __shfl_sync(0xffffffffu, end_st, 0);
        const float pb_st = __shfl_sync(0xffffffffu, end_st, 1);
#endif
        if (lane < TW) {
            float ba = 0.f, bb = 0.f;
#pragma unroll
            for (int k = 0; k < NCOMP; ++k) {
                ba += pa[k] * ray_ext[k];
                bb += pb[k] * ray_ext[k];
            }
#ifdef STRATO
            ba += pa_st * ray_st_ext;
            bb += pb_st * ray_st_ext;
#endif
            sp_b = ba;
            seg_be = bb;
        }
        const float seg_tau = __shfl_up_sync(0xffffffffu, tau_lane - tc_lane, 16);
        // Build one point per active lane, then reuse the batch across wavelengths.
        for (int step0 = 0; step0 < nq; step0 += FAST_BATCH) {
            const int nb = min(FAST_BATCH, nq - step0);
            __syncwarp();  // every lane has finished reading the previous fpts/fmp batch
            const bool is_last = (step0 + nb == nq);
            const NodeWeights node =
                quadrature_node(step0 + lane, nq, lane < nb, gu, gw, gu_l, gw_l);
            float tk = 0.f;
            if (lane < nb)
                tk = point_first(fpts[lane], p, d, fB, dl, path, node.u,
                                 node.w, h, nh, chi, nc, profile, sun_h, nsh, sun_col, nsx,
#ifdef STRATO
                                 st_sun_col,
#else
                                 nullptr,
#endif
                                 table_scale);
            float prev_t = __shfl_up_sync(0xffffffffu, tk, 1);
            if (lane == 0)
                prev_t = sp_t;
            float curr_t = tk;
            if (is_last && lane == nb)
                curr_t = path.end();
            const int n_panels = nb + (is_last ? 1 : 0);
            if (lane < n_panels) {
                const float tm = (prev_t + curr_t) * .5f;
                float mp_tmp[NCOMP], mp_st = 0.f;
                profile_at(path.height(tm), profile, mp_tmp, mp_st);
                float *row = fmp + lane * fmp_stride;
#pragma unroll
                for (int k = 0; k < NCOMP; ++k)
                    row[k] = mp_tmp[k];
#ifdef STRATO
                row[NCOMP] = mp_st;
                row[NCOMP + 1] = path.width(prev_t, curr_t) / 6.f;
#else
                row[NCOMP] = path.width(prev_t, curr_t) / 6.f;
#endif
            }
            sp_t = __shfl_sync(0xffffffffu, tk, nb - 1);
            __syncwarp();
#ifdef HG_TABLE_ON
            if (use_table) {
                // Two samples per warp: half-warp 0 owns bi, half-warp 1 owns bi + 1.
                for (int bi = 0; bi < nb; bi += 2) {
                    const bool has_odd = (bi + 1 < nb);
                    const int my_bi = (half && has_odd) ? (bi + 1) : bi;
                    const bool active = (w < TW) && (half == 0 || has_odd);
                    const FirstPoint &pt = fpts[my_bi];
                    float val[4] = {};
                    float bk = 0.f, bm = 0.f;
                    const float *mp_row = fmp + my_bi * fmp_stride;
                    const float dt6 = mp_row[fmp_stride - 1];
                    if (active) {
                        float ga = 0.f;
#ifdef STRATO
                        float st_ga = 0.f;
                        const int density_bits =
                            __float_as_int(pt.prof[1]) | __float_as_int(pt.st_prof);
                        if ((density_bits & 0x7fffffff) != 0) {
                            const float2 gv =
                                ground_hg_strato_at((const float2 *const *)gval, pt, w);
                            ga = gv.x;
                            st_ga = gv.y;
                        }
#else
                        if (pt.prof[1] != 0.f)
                            ga = ground_hg_at((const float *const *)gval, pt, w);
#endif
                        float sun = 0.f;
                        if (pt.lit) {
                            float od = 0.f;
#pragma unroll
                            for (int k = 0; k < NCOMP; ++k)
                                od += pt.sc[k] * ray_ext[k];
#ifdef STRATO
                            od += pt.st_sc * ray_st_ext;
#endif
                            sun = expf(-od);
                        }
                        const float beam = (pt.prof[1] * ray_asca) * (sun * phase_value + ga);
                        const float ray_s = (sun * pt.prof[0]) * ray_ext[0];
#pragma unroll
                        for (int k = 0; k < 4; ++k)
                            val[k] = ray_s * (mix * (float)(3 / (8 * PI)) * dir_r[k] +
                                              (1.f - mix) * (float)(1 / (8 * PI)) * pu_r[k]) +
                                     (beam * pu_r[k]) / 2.f;
#ifdef STRATO
                        const float sb =
                            (pt.st_prof * ray_st_sca) * (sun * ray_st_sunphase + st_ga);
#pragma unroll
                        for (int k = 0; k < 4; ++k)
                            val[k] += (sb * pu_r[k]) / 2.f;
#endif
                        const float density = pt.prof[0];
                        const float4 swv = *(const float4 *)pt.sw;
                        const float sw_arr[4] = {swv.x, swv.y, swv.z, swv.w};
                        const int4 cells4 = *(const int4 *)pt.cell;
                        const int cc_arr[4] = {cells4.x, cells4.y, cells4.z, cells4.w};
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            const int cc = cc_arr[c];
                            const float corner_sw = sw_arr[c];
                            float rm[4];
#pragma unroll
                            for (int k = 0; k < 4; ++k)
                                rm[k] = gm[((int64_t)cc * 4 + k) * FW + GW(w)];
                            const float tr = (rm[0] + rm[1]) + rm[2];
#pragma unroll
                            for (int comp = 0; comp < 4; ++comp) {
                                const float4 tv = *(const float4 *)(pt.T + 4 * comp);
                                float rot = 0.f;
                                rot += tv.x * rm[0];
                                rot += tv.y * rm[1];
                                rot += tv.z * rm[2];
                                rot += tv.w * rm[3];
                                const float tensor =
                                    density * (mix * rot + ((1.f - mix) / 3.f * tr) * pu_r[comp]);
                                val[comp] += corner_sw * tensor;
                            }
                        }
#pragma unroll
                        for (int k = 0; k < NCOMP; ++k) {
                            bk += pt.prof[k] * ray_ext[k];
                            bm += mp_row[k] * ray_ext[k];
                        }
#ifdef STRATO
                        bk += pt.st_prof * ray_st_ext;
                        bm += mp_row[NCOMP] * ray_st_ext;
#endif
                    }
                    const float bk_even = __shfl_up_sync(0xffffffffu, bk, 16);
                    if (half == 0 && w < TW)
                        sp_acc += dt6 * ((sp_b + bk) + 4.f * bm);
                    const float acc_even = __shfl_up_sync(0xffffffffu, sp_acc, 16);
                    float my_acc = sp_acc;
                    if (half == 1 && active)
                        my_acc = acc_even + dt6 * ((bk_even + bk) + 4.f * bm);
                    const float acc_odd = __shfl_down_sync(0xffffffffu, my_acc, 16);
                    const float bk_odd = __shfl_down_sync(0xffffffffu, bk, 16);
                    if (half == 0 && w < TW) {
                        sp_acc = has_odd ? acc_odd : sp_acc;
                        sp_b = has_odd ? bk_odd : bk;
                    }
                    float paired[4] = {};
                    if (active) {
                        const float att = pt.ds * expf(-(seg_tau + my_acc));
#pragma unroll
                        for (int k = 0; k < 4; ++k)
                            paired[k] = val[k] * att;
                    }
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const float v_odd = __shfl_down_sync(0xffffffffu, paired[k], 16);
                        if (lane < TW) {
                            kah(lane_rad[k], lane_rc[k], paired[k]);
                            if (has_odd)
                                kah(lane_rad[k], lane_rc[k], v_odd);
                        }
                    }
                }
            } else
#endif
            for (int bi = 0; bi < nb; ++bi) {
                const FirstPoint &pt = fpts[bi];
                float ga = 0.f;
#ifdef STRATO
                float st_ga = 0.f;
                const int density_bits = __float_as_int(pt.prof[1]) | __float_as_int(pt.st_prof);
                if ((density_bits & 0x7fffffff) != 0) {
                    gf_sums(pt, lane, ground_phase, goff, gdir, gval, st_chi, aerosol_g, ga,
                            st_ga, asca + FW);
                }
#else
                if (pt.prof[1] != 0.f) {
                    const float pmu = pt.mu, pexd = pt.exd, paey = fabsf(pt.eyd);
#pragma unroll
                    for (int corner = 0; corner < 4; ++corner) {
                        const int cc = pt.cell[corner];
                        const float swc = pt.sw[corner];
                        const int64_t je = goff[cc + 1];
                        for (int64_t j0 = goff[cc]; j0 < je; j0 += 32) {
                            const int64_t j = j0 + lane;
                            if constexpr (!TransportPolicy::tropo_mie) {
                                if (j < je) {
                                    float m0 = pmu * gdir[3 * j + 2] + pexd * gdir[3 * j],
                                          m1 = paey * gdir[3 * j + 1];
                                    ground_phase[lane] =
                                        (hg(clip(m0 + m1, -1.f, 1.f), aerosol_g) +
                                         hg(clip(m0 - m1, -1.f, 1.f), aerosol_g)) /
                                        2.f;
                                }
                                __syncwarp();
                            }
                            const int count = (int)((je - j0) < 32 ? (je - j0) : 32);
                            if (lane < TW) {
                                const float *gq = gval + j0 * FW + GW(lane);
                                if constexpr (TransportPolicy::tropo_mie) {
                                    for (int k = 0; k < count; ++k) {
                                        const int64_t jj = j0 + k;
                                        float m0 =
                                            pmu * gdir[3 * jj + 2] + pexd * gdir[3 * jj],
                                              m1 = paey * gdir[3 * jj + 1];
                                        float ph =
                                            (tropo_phase(m0 + m1, GW(lane), TROPO_LUT) +
                                             tropo_phase(m0 - m1, GW(lane), TROPO_LUT)) /
                                            2.f;
                                        ga += (swc * ph) * gq[k * FW];
                                    }
                                } else {
                                    int k = 0;
                                    for (; k + 8 <= count; k += 8) {
                                        float g[8], ph[8];
#pragma unroll
                                        for (int q = 0; q < 8; ++q) {
                                            g[q] = gq[(k + q) * FW];
                                            ph[q] = ground_phase[k + q];
                                        }
#pragma unroll
                                        for (int q = 0; q < 8; ++q)
                                            ga += (swc * ph[q]) * g[q];
                                    }
                                    for (; k < count; ++k)
                                        ga += (swc * ground_phase[k]) * gq[k * FW];
                                }
                            }
                            if constexpr (!TransportPolicy::tropo_mie)
                                __syncwarp();
                        }
                    }
                }
#endif
                // Combine direct sunlight and ground light at this node.
                if (lane < TW) {
                    float sun = 0.f;
                    if (pt.lit) {
                        float od = 0.f;
#pragma unroll
                        for (int k = 0; k < NCOMP; ++k)
                            od += pt.sc[k] * ray_ext[k];
#ifdef STRATO
                        od += pt.st_sc * ray_st_ext;
#endif
                        sun = expf(-od);
                    }
                    const float beam = (pt.prof[1] * ray_asca) * (sun * phase_value + ga);
                    const float ray_s = (sun * pt.prof[0]) * ray_ext[0];
                    float val[4];
#pragma unroll
                    for (int k = 0; k < 4; ++k)
                        val[k] = ray_s * (mix * (float)(3 / (8 * PI)) * dir_r[k] +
                                          (1.f - mix) * (float)(1 / (8 * PI)) * pu_r[k]) +
                                 (beam * pu_r[k]) / 2.f;
#ifdef STRATO
                    const float sb = (pt.st_prof * ray_st_sca) * (sun * ray_st_sunphase + st_ga);
#pragma unroll
                    for (int k = 0; k < 4; ++k)
                        val[k] += (sb * pu_r[k]) / 2.f;
#endif
                    const float density = pt.prof[0];
                    const float4 swv = *(const float4 *)pt.sw;
                    const float sw_arr[4] = {swv.x, swv.y, swv.z, swv.w};
                    const int4 cells4 = *(const int4 *)pt.cell;
                    const int cc_arr[4] = {cells4.x, cells4.y, cells4.z, cells4.w};
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const int cc = cc_arr[c];
                        const float corner_sw = sw_arr[c];
                        float rm[4];
#pragma unroll
                        for (int k = 0; k < 4; ++k)
                            rm[k] = gm[((int64_t)cc * 4 + k) * FW + GW(lane)];
                        const float tr = (rm[0] + rm[1]) + rm[2];
#pragma unroll
                        for (int comp = 0; comp < 4; ++comp) {
                            const float4 tv = *(const float4 *)(pt.T + 4 * comp);
                            float rot = 0.f;
                            rot += tv.x * rm[0];
                            rot += tv.y * rm[1];
                            rot += tv.z * rm[2];
                            rot += tv.w * rm[3];
                            const float tensor =
                                density * (mix * rot + ((1.f - mix) / 3.f * tr) * pu_r[comp]);
                            val[comp] += corner_sw * tensor;
                        }
                    }
                    const float *mp_row = fmp + bi * fmp_stride;
                    float bk = 0.f, bm = 0.f;
#pragma unroll
                    for (int k = 0; k < NCOMP; ++k) {
                        bk += pt.prof[k] * ray_ext[k];
                        bm += mp_row[k] * ray_ext[k];
                    }
#ifdef STRATO
                    bk += pt.st_prof * ray_st_ext;
                    bm += mp_row[NCOMP] * ray_st_ext;
#endif
                    sp_acc += mp_row[fmp_stride - 1] * ((sp_b + bk) + 4.f * bm);
                    sp_b = bk;
                    const float att = pt.ds * expf(-((tau_lane - tc_lane) + sp_acc));
#pragma unroll
                    for (int k = 0; k < 4; ++k)
                        kah(lane_rad[k], lane_rc[k], val[k] * att);
                }
            }
            if (is_last && lane < TW) {
                const float *mp_end = fmp + nb * fmp_stride;
                float bm_end = 0.f;
#pragma unroll
                for (int k = 0; k < NCOMP; ++k)
                    bm_end += mp_end[k] * ray_ext[k];
#ifdef STRATO
                bm_end += mp_end[NCOMP] * ray_st_ext;
#endif
                sp_acc += mp_end[fmp_stride - 1] * ((sp_b + seg_be) + 4.f * bm_end);
                kah(tau_lane, tc_lane, sp_acc);
            }
        }
    }
    // Publish the four accumulated components for this wavelength.
    if (lane < TW) {
        float *output = phase == 2 ? query : ray_rads;
        float4 *dst = (float4 *)(output + (ray - ray_lo) * (4 * TW) + 4 * lane);
        *dst = make_float4(lane_rad[0], lane_rad[1], lane_rad[2], lane_rad[3]);
    }
}
#endif // !LUT_ONLY
