// ---- Corner shading and cache reuse ----
// Read the sample accessors in sample_views.cu and the SH reductions in quadrature.cu.
// The tags identify the previous four cells. di and dj measure grid offsets from the first one.
// Compare reuse_corners, trace_accumulate and _transport in numpy_reference.py.

#ifndef LUT_ONLY

template <class Record>
template <int Dst, int Src>
__device__ __forceinline__ void
Transport<Record>::reuse_fast_corner(float (&cache)[4][TW], int (&tags)[4], int target_cc) const {
    if (tags[Src] == target_cc) {
#pragma unroll
        for (int w = 0; w < TW; ++w)
            cache[Dst][w] = cache[Src][w];
        if constexpr (SH_L == 32) {
            if (lane == 0) {
#pragma unroll
                for (int w = 0; w < TW; ++w)
                    warm_c32[Dst * TW + w] = warm_c32[Src * TW + w];
            }
        }
        tags[Dst] = target_cc;
    }
}

// Reuse cached Fourier coefficients or compute them before rotating the corner tensors.
// Every lane participates in the reductions; only wavelength owners accumulate.
template <class Record>
template <class View>
__device__ __forceinline__ void
Transport<Record>::shade_corners(RayState &r, SampleScratch &scratch, int64_t ray, uint32_t seg,
                                 int step, const SampleLane &ownership, const View &view) {
    if constexpr (TransportPolicy::fast_warm) {
        const int c0 = view.cell(0);
        if (r.tags[0] >= 0 && r.tags[0] != c0) {
            const int di = c0 / nc - r.tags[0] / nc, dj = c0 % nc - r.tags[0] % nc;
            if (di == 0 && dj == 1) {
                reuse_fast_corner<0, 1>(r.cache, r.tags, view.cell(0));
                reuse_fast_corner<2, 3>(r.cache, r.tags, view.cell(2));
            } else if (di == 0 && dj == -1) {
                reuse_fast_corner<1, 0>(r.cache, r.tags, view.cell(1));
                reuse_fast_corner<3, 2>(r.cache, r.tags, view.cell(3));
            } else if (di == 1 && dj == 0) {
                reuse_fast_corner<0, 2>(r.cache, r.tags, view.cell(0));
                reuse_fast_corner<1, 3>(r.cache, r.tags, view.cell(1));
            } else if (di == -1 && dj == 0) {
                reuse_fast_corner<2, 0>(r.cache, r.tags, view.cell(2));
                reuse_fast_corner<3, 1>(r.cache, r.tags, view.cell(3));
            } else if (di == 1 && dj == 1) {
                reuse_fast_corner<0, 3>(r.cache, r.tags, view.cell(0));
            } else if (di == 1 && dj == -1) {
                reuse_fast_corner<1, 2>(r.cache, r.tags, view.cell(1));
            } else if (di == -1 && dj == 1) {
                reuse_fast_corner<2, 1>(r.cache, r.tags, view.cell(2));
            } else if (di == -1 && dj == -1) {
                reuse_fast_corner<3, 0>(r.cache, r.tags, view.cell(3));
            }
        }
        const bool any_live =
            !TransportPolicy::thin_layers ||
            layer_live(live_a, live_a_hi, view.ir()) ||
            layer_live(live_a, live_a_hi, view.ir() + 1) ||
            (ProfilePolicy::strato &&
             (layer_live(live_s, live_s_hi, view.ir()) ||
              layer_live(live_s, live_s_hi, view.ir() + 1)));
        if (any_live) {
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
        for (int corner = 0; corner < 4; corner++) {
            const int cc = view.cell(corner), ir = view.ir() + corner / 2;
            const bool sk_a = !TransportPolicy::thin_layers || layer_live(live_a, live_a_hi, ir) ||
                              (ProfilePolicy::strato && layer_live(live_s, live_s_hi, ir));
            float own_aero = 0.f;
            if (sk_a) {
                if (r.tags[corner] != cc)
                    contract_corner_paired(r.cache, warm_c32, r.tags, r.y, src_sh, lane, corner, cc);
                own_aero = reduce_scatter_corner_ptr(
                    r.cache, warm_c32 ? warm_c32 + corner * TW : nullptr, warm_cm, corner, lane);
            }
            if (ownership.active) {
                const int w = ownership.wave;
                const float corner_sw = view.weight(corner);
                float rm[4];
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    rm[k] = src[((int64_t)cc * TransportPolicy::source_rows + k) * FW + GW(w)];
#ifdef LAYERED_AIR
                // The air of the emitting point's shell; the tensor rows carry no density.
                float density = view.sample.prof[0];
#else
                float density = support_value(view.height(), hr[ir], true);
#endif
                float aero = sk_a ? support_value(view.height(),
                                                  TransportPolicy::combined_sh ? own_aero : own_aero * ha[ir],
                                                  false)
                                  : 0.f;
                float tr = (rm[0] + rm[1]) + rm[2], tensors[3];
#pragma unroll
                for (int component = 0; component < 4; component++) {
                    if (component == 3 && phase == 1)
                        continue;
                    float rot = view.rotate(component, rm);
                    const float puc = r.pu_r[component];
                    float tensor = density * (mix * rot + ((1.f - mix) / 3.f * tr) * puc);
                    tensor += (aero * puc) / 2.f;
                    r.lane_val[component] += corner_sw * tensor;
                    if (component < 3)
                        tensors[component] = tensor;
                }
                const float trace = (tensors[0] + tensors[1]) + tensors[2];
                const bool good = trace >= TRACE_MIN;
                r.lane_log += good ? corner_sw * logf(trace) : 0.f;
                r.lane_wg += good ? corner_sw : 0.f;
                r.lane_am += good ? corner_sw * trace : 0.f;
            }
            __syncwarp();
        }
    } else {
        Record &s = samples[warp];
        if (!first && !NOSH_ON && r.tags[0] >= 0) {
            int di = s.cell[0] / nc - r.tags[0] / nc, dj = s.cell[0] % nc - r.tags[0] % nc;
            if (di == 0 && dj == 1) {
                reuse_corner<0, 1>(s, r.cache, r.scache, r.tags, lane);
                reuse_corner<2, 3>(s, r.cache, r.scache, r.tags, lane);
            } else if (di == 0 && dj == -1) {
                reuse_corner<1, 0>(s, r.cache, r.scache, r.tags, lane);
                reuse_corner<3, 2>(s, r.cache, r.scache, r.tags, lane);
            } else if (di == 1 && dj == 0) {
                reuse_corner<0, 2>(s, r.cache, r.scache, r.tags, lane);
                reuse_corner<1, 3>(s, r.cache, r.scache, r.tags, lane);
            } else if (di == -1 && dj == 0) {
                reuse_corner<2, 0>(s, r.cache, r.scache, r.tags, lane);
                reuse_corner<3, 1>(s, r.cache, r.scache, r.tags, lane);
            } else if (di == 1 && dj == 1) {
                reuse_corner<0, 3>(s, r.cache, r.scache, r.tags, lane);
            } else if (di == 1 && dj == -1) {
                reuse_corner<1, 2>(s, r.cache, r.scache, r.tags, lane);
            } else if (di == -1 && dj == 1) {
                reuse_corner<2, 1>(s, r.cache, r.scache, r.tags, lane);
            } else if (di == -1 && dj == -1) {
                reuse_corner<3, 0>(s, r.cache, r.scache, r.tags, lane);
            }
        }
        if (TransportPolicy::preload && ownership.active) {
            if (!first) {
#pragma unroll
                for (int i = 0; i < 2; i++) {
                    scratch.air[i] = hr[view.ir() + i];
                    scratch.strato[i] = st_density[view.ir() + i];
                }
#pragma unroll
                for (int corner = 0; corner < 4; corner++) {
                    scratch.aero[corner] =
                        aerosol_record(seg, ray, ownership.sample, corner)[ownership.wave];
                    const int64_t pc = view.cell(corner);
#pragma unroll
                    for (int k = 0; k < 4; k++)
                        scratch.rm[corner][k] =
                            src[(pc * SRC_ROWS_ST + k) * FW + GW(ownership.wave)];
                }
            }
            if (sinv_mode == 2)
                scratch.column.preload_from(column_record(seg, ray, ownership.sample));
        }
#pragma unroll
        for (int corner = 0; corner < 4; corner++) {
            int cc = view.cell(corner), ir = view.ir() + corner / 2;
            const bool sk_a = !TransportPolicy::thin_layers || layer_live(live_a, live_a_hi, ir);
            const bool sk_s = !TransportPolicy::thin_layers || layer_live(live_s, live_s_hi, ir);
            if (!first && !NOSH_ON && r.tags[corner] != cc)
                contract_corner(s, r.cache, r.scache, r.tags, r.y, src_sh, lane, corner, cc,
                                nh * nc, sk_a, sk_s);
            // Do not access cache[corner][lane]: retain compile-time wave indexes
            // so the Fourier cache can stay register promoted. Every lane executes
            // every shuffle; the selected owner keeps one reduced wavelength.
            float own_aero = 0.f;
            float own_saero = 0.f;
            if constexpr (TransportPolicy::reduce_scatter) {
                if (!first) {
                    if ((sk_a || (TransportPolicy::combined_sh && sk_s)) && !NOSH_ON)
                        own_aero = reduce_scatter_corner(r.cache, s.c32, s.cm, corner, lane);
                    if (sk_s) {
                        if constexpr (TransportPolicy::strato && !TransportPolicy::combined_sh)
                            own_saero =
                                reduce_scatter_corner(r.scache, s.st_c32, s.cm, corner, lane);
                    }
                }
                if constexpr (TransportPolicy::column_records) {
                    if (!first) {
                        if (SLIM_ON) {
                            if constexpr (TransportPolicy::preload)
                                own_aero = ownership.active ? scratch.aero[corner] : 0.f;
                            else
                                own_aero =
                                    lane < TW ? aerosol_record(seg, ray, step, corner)[lane] : 0.f;
                        } else if (PROD_ON && lane < TW)
                            aerosol_record(seg, ray, step, corner)[lane] = own_aero;
                    }
                }
            } else {
                if (!first) {
#pragma unroll
                    for (int w = 0; w < TW; w++) {
                        float aero = s.cm[lane] * r.cache[corner][w];
                        if (lane == 0)
                            aero += s.cm[32] * s.c32[corner][w];
                        for (int stride = 16; stride; stride >>= 1)
                            aero += __shfl_down_sync(0xffffffff, aero, stride);
                        aero = __shfl_sync(0xffffffff, aero, 0);
                        if (lane == w)
                            own_aero = aero;
                        if constexpr (TransportPolicy::strato) {
                            float saero = s.cm[lane] * r.scache[corner][w];
                            if (lane == 0)
                                saero += s.cm[32] * s.st_c32[corner][w];
                            for (int stride = 16; stride; stride >>= 1)
                                saero += __shfl_down_sync(0xffffffff, saero, stride);
                            saero = __shfl_sync(0xffffffff, saero, 0);
                            if (lane == w)
                                own_saero = saero;
                        }
                    }
                }
            }
            bool bad_trace = false;
            if (ownership.active && !NOOUT_ON) {
                int w = ownership.wave;
                float aero = own_aero;
                const float corner_sw = view.weight(corner);
                float saero = own_saero;
                float rm[4];
                for (int k = 0; k < 4; ++k) {
                    if (first)
                        rm[k] = gm[((int64_t)cc * 4 + k) * FW + GW(w)];
                    else if constexpr (TransportPolicy::preload)
                        rm[k] = scratch.rm[corner][k];
                    else
                        rm[k] = src[((int64_t)cc * TransportPolicy::source_rows + k) * FW + GW(w)];
                }
                float density = first
                                    ? s.prof[0]
                                    : (TransportPolicy::preload ? scratch.air[corner / 2] : hr[ir]);
                if constexpr (!TransportPolicy::combined_sh)
                    if (!first)
                        aero *= ha[ir];
                if constexpr (TransportPolicy::strato)
                    if (!first)
                        saero *=
                            TransportPolicy::preload ? scratch.strato[corner / 2] : st_density[ir];
                if (!first) {
                    density = support_value(view.height(), density, true);
                    aero = support_value(view.height(), aero, false);
                    if constexpr (TransportPolicy::strato) {
                        saero = support_value(view.height(), saero, false);
                    }
                }
                float tr = (rm[0] + rm[1]) + rm[2], tensors[3];
#pragma unroll
                for (int component = 0; component < 4; component++) {
                    if (component == 3 && phase == 1)
                        continue;
                    float rot = view.rotate(component, rm);
                    const float puc = TransportPolicy::warm ? r.pu_r[component] : r.pu[component];
                    float tensor = density * (mix * rot + ((1.f - mix) / 3.f * tr) * puc);
                    tensor += (aero * puc) / 2.f;
                    if constexpr (TransportPolicy::strato) {
                        if (!first)
                            tensor += (saero * puc) / 2.f;
                    }
                    if constexpr (TransportPolicy::warm) {
                        r.lane_val[component] += corner_sw * tensor;
                    } else {
                        s.val[w][component] += s.sw[corner] * tensor;
                    }
                    if (component < 3)
                        tensors[component] = tensor;
                }
                if (!first) {
                    float trace = (tensors[0] + tensors[1]) + tensors[2];
                    if constexpr (TransportPolicy::warm) {
                        // Log-space blend: traces below TRACE_MIN (or NaN) stay out of
                        // the log moments but stay in lane_val.
                        const float cw = corner_sw;
                        const bool good = trace >= TRACE_MIN;
                        r.lane_log += good ? cw * logf(trace) : 0.f;
                        r.lane_wg += good ? cw : 0.f;
                        r.lane_am += good ? cw * trace : 0.f;
                    } else {
                        // K_FIRST=1 only; the !first branch never runs.
                        bad_trace = !(trace >= TRACE_MIN) && s.sw[corner] != 0.f;
                        s.logs[w] += s.sw[corner] * logf(fmaxf(trace, TRACE_MIN));
                    }
                }
            }
            if constexpr (!TransportPolicy::warm) {
                // K_FIRST=1 only; the !first branch never runs.
                uint32_t bad = __ballot_sync(0xffffffff, bad_trace);
                if (lane == 0 && !first)
                    s.positive &= ~bad;
            }
            // Order shared consumers before lane-0 c32 copies / next corner, and
            // complete all val/log writes before the next point/attenuation phase.
            __syncwarp();
        }
    }
}
#endif // !LUT_ONLY
