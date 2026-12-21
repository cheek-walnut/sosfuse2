// ---- Fast first-light integration ----
// Read point_first in geometry.cu and the ground interpolation helpers in direction_tables.cu.
// A warp shares a batch of points across wavelength lanes and writes one ray.
// Compare sample, SimpsonPrefix and _transport in numpy_reference.py.

#ifndef LUT_ONLY

struct FirstGround {
    float tropo = 0.f, strato = 0.f;
};

__device__ __forceinline__ bool scatters_ground(const FirstPoint &point) {
#ifdef STRATO
    const int bits = __float_as_int(point.prof[1]) | __float_as_int(point.st_prof);
    return (bits & 0x7fffffff) != 0;
#else
    return point.prof[1] != 0.f;
#endif
}

// Direct ground sums use warp scratch. Every lane must visit the same point.
__device__ __forceinline__ FirstGround first_ground_sum(const TransportInputs &in, const FirstPoint &point,
                                                       int lane, float *scratch) {
    FirstGround light;
    if (!scatters_ground(point))
        return light;
    if constexpr (ProfilePolicy::strato)
        gf_sums(point, lane, scratch, in.goff, in.gdir, in.gval, in.st_chi, in.aerosol_g,
                light.tropo, light.strato, in.asca + FW);
    else
        light.tropo = tropo_ground_sum(point, in, lane, scratch);
    return light;
}

#ifdef HG_TABLE_ON
// Table lookups are independent. The two half warps can visit different points.
__device__ __forceinline__ FirstGround first_ground_table(const TransportInputs &in,
                                                         const FirstPoint &point, int w) {
    if (!scatters_ground(point))
        return {};
#ifdef STRATO
    const float2 pair = ground_hg_at(reinterpret_cast<const float2 *const *>(in.gval), point, w);
    return {pair.x, pair.y};
#else
    return {ground_hg_at(reinterpret_cast<const float *const *>(in.gval), point, w), 0.f};
#endif
}
#endif

// One lane caches one wavelength for the entire ray. A table lookup repeats
// the wavelengths in the upper half warp for the second node of each pair.
struct FirstWave {
    float ext[NCOMP] = {};
    float scattering = 0.f, phase = 0.f;
    float st_ext = 0.f, st_sca = 0.f, st_phase = 0.f;
    const RayFrame &basis;

    __device__ __forceinline__ FirstWave(const TransportInputs &in, const RayFrame &frame,
                                         float cosine, int w) : basis(frame) {
        if (w >= TW)
            return;
#pragma unroll
        for (int k = 0; k < NCOMP; ++k)
            ext[k] = in.ext[k * FW + GW(w)];
        scattering = in.asca[GW(w)];
        if constexpr (TransportPolicy::tropo_mie)
            phase = tropo_phase(cosine, GW(w), in.asca + FW);
        else
            phase = hg(cosine, in.aerosol_g);
        if constexpr (ProfilePolicy::strato) {
            st_ext = in.st_ext[GW(w)];
            st_sca = in.st_sca[GW(w)];
            st_phase = mie_phase(cosine, GW(w), in.st_chi);
        }
    }

    __device__ __forceinline__ float extinction(const float *values, float strato) const {
        float result = 0.f;
#pragma unroll
        for (int k = 0; k < NCOMP; ++k)
            result += values[k] * ext[k];
        if constexpr (ProfilePolicy::strato)
            result += strato * st_ext;
        return result;
    }

    template <class Point>
    __device__ __forceinline__ float extinction(const Point &point) const {
        if constexpr (ProfilePolicy::strato)
            return extinction(point.prof, point.st_prof);
        return extinction(point.prof, 0.f);
    }

    __device__ __forceinline__ void shade(const TransportInputs &in, const FirstPoint &point, int w,
                                          const FirstGround &ground, float *value) const {
        float sun = 0.f;
        if (point.lit) {
#ifdef STRATO
            sun = expf(-extinction(point.sc, point.st_sc));
#else
            sun = expf(-extinction(point.sc, 0.f));
#endif
        }
        const float beam = (point.prof[1] * scattering) * (sun * phase + ground.tropo);
        const float ray = (sun * point.prof[0]) * ext[0];
        float strato_beam = 0.f;
#ifdef STRATO
        strato_beam = (point.st_prof * st_sca) * (sun * st_phase + ground.strato);
#endif
        first_source(value, basis.pu, basis.direct, in.mix, ray, beam, strato_beam);

        // Rotate the four ground tensors into the ray frame before interpolation.
        const float4 weights = *(const float4 *)point.sw;
        const float sw[4] = {weights.x, weights.y, weights.z, weights.w};
        const int4 ids = *(const int4 *)point.cell;
        const int cells[4] = {ids.x, ids.y, ids.z, ids.w};
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            float rm[4];
#pragma unroll
            for (int k = 0; k < 4; ++k)
                rm[k] = in.gm[((int64_t)cells[c] * 4 + k) * FW + GW(w)];
            const float trace = (rm[0] + rm[1]) + rm[2];
#pragma unroll
            for (int component = 0; component < 4; ++component) {
                const float4 row = *(const float4 *)(point.T + 4 * component);
                float rot = 0.f;
                rot += row.x * rm[0];
                rot += row.y * rm[1];
                rot += row.z * rm[2];
                rot += row.w * rm[3];
                const float tensor = point.prof[0] *
                    (in.mix * rot + ((1.f - in.mix) / 3.f * trace) * basis.pu[component]);
                value[component] += sw[c] * tensor;
            }
        }
    }
};

template <class Record>
__device__ __forceinline__ void
Transport<Record>::trace_fast_first_ray(int cell, int64_t ray, int64_t ray_lo) {
    const float *p = starts + 5 * (int64_t)cell, *target = targets + 9 * cell, *d = dirs + 3 * ray;
    if (lane == 0) {
        for (int k = 0; k < 9; ++k)
            fB[k] = target[k];
        frame->project(target, d, fB);
    }
    __syncwarp();
    const int w = lane % SampleLane::half_width;
    const FirstWave wave(*this, *frame, d[2], w);
#ifdef HG_TABLE_ON
    const bool use_table = (goff == nullptr);
    const float table_scale = use_table ? (HG_ANGLE_BINS / (float)PI) : 0.f;
#else
    const float table_scale = 0.f;
#endif
    const float gu_l = (lane < nq && nq <= 32) ? gu[lane] : 0.f;
    const float gw_l = (lane < nq && nq <= 32) ? gw[lane] : 0.f;
    float lane_rad[4] = {}, lane_rc[4] = {};
    float tau_lane = 0.f, tc_lane = 0.f;
    const uint32_t sb = edge_off[ray], se_idx = edge_off[ray + 1];
    // Walk stored segments in ray order. tau_lane and tc_lane hold the compensated optical depth.
    for (uint32_t seg = sb; seg + 1 < se_idx; ++seg) {
        const float length = fabsf(edges[seg].signed_length);
        if (length <= 1e-8f)
            continue;
        const bool low = (lower[ray] >> (seg - sb)) & 1;
        const PathSegment path = path_segment(p, ray_geometry[ray], edges + seg, low);
        float previous = path.start();
        PairedPrefix prefix;
        float end_extinction = 0.f;
        const auto ends = endpoint_profiles(path, profile, lane);
        if (lane < TW) {
            prefix.left = wave.extinction(ends.start, ends.start_st);
            end_extinction = wave.extinction(ends.end, ends.end_st);
        }
        const float segment_tau = __shfl_up_sync(0xffffffffu, tau_lane - tc_lane, SampleLane::half_width);
        for (int start = 0; start < nq; start += FAST_BATCH) {
            const int count = min(FAST_BATCH, nq - start);
            const bool last = start + count == nq;
            __syncwarp();  // every lane has finished reading the previous batch
            const auto node = quadrature_node(start + lane, nq, lane < count, gu, gw, gu_l, gw_l);
            float t = 0.f;
            if (lane < count)
                t = point_first(fpts[lane], p, d, fB, frame->dl, path, node.u, node.w,
                                h, nh, chi, nc, profile, sun_h, nsh, sun_col, nsx, st_sun_col, table_scale);
            const auto bounds = panel_bounds(path, lane, count, last, t, previous);
            if (bounds.active) {
                float mid[NCOMP], strato = 0.f;
                profile_at(path.height(bounds.midpoint()), profile, mid, strato);
                first_panels[lane].store(mid, strato);
                first_panels[lane].width6 = path.width(bounds.left, bounds.right) / 6.f;
            }
            previous = __shfl_sync(0xffffffffu, t, count - 1);
            __syncwarp();  // wavelength lanes now read the staged points and midpoints
#ifdef HG_TABLE_ON
            if (use_table) {
                for (int i = 0; i < count; i += 2) {
                    const auto owner = SampleLane::paired(lane, i, count);
                    const FirstPoint &point = fpts[owner.sample];
                    const PanelSample &mid = first_panels[owner.sample];
                    float value[4] = {}, node_ext = 0.f, mid_ext = 0.f;
                    if (owner.active) {
                        const auto ground = first_ground_table(*this, point, w);
                        wave.shade(*this, point, w, ground, value);
                        node_ext = wave.extinction(point);
                        mid_ext = wave.extinction(mid);
                    }
                    const float here = prefix.advance<false>(lane, owner, mid.width6, node_ext, mid_ext);
                    if (owner.active) {
                        const float attenuation = point.ds * expf(-(segment_tau + here));
#pragma unroll
                        for (int k = 0; k < 4; ++k)
                            value[k] *= attenuation;
                    }
                    accumulate_pair<4>(lane, owner, value, lane_rad, lane_rc);
                }
            } else
#endif
            {
                for (int i = 0; i < count; ++i) {
                    const FirstPoint &point = fpts[i];
                    const auto ground = first_ground_sum(*this, point, lane, ground_phase);
                    if (lane < TW) {
                        float value[4];
                        wave.shade(*this, point, lane, ground, value);
                        const PanelSample &mid = first_panels[i];
                        const float node_ext = wave.extinction(point);
                        prefix.integral = PairedPrefix::panel<false>(prefix.integral, mid.width6,
                                                                    prefix.left, node_ext, wave.extinction(mid));
                        prefix.left = node_ext;
                        const float attenuation = point.ds * expf(-((tau_lane - tc_lane) + prefix.integral));
#pragma unroll
                        for (int k = 0; k < 4; ++k)
                            kah(lane_rad[k], lane_rc[k], value[k] * attenuation);
                    }
                }
            }
            if (last && lane < TW) {
                const PanelSample &tail = first_panels[count];
                prefix.integral = PairedPrefix::panel<false>(prefix.integral, tail.width6, prefix.left,
                                                            end_extinction, wave.extinction(tail));
                kah(tau_lane, tc_lane, prefix.integral);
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
