// ---- Fast warm ray consumer ----
// Read fast_transport.cu for the point records and angular tables that feed this kernel.
// Follow sos_fast_slim from the shared grid through the segment walk to the boundary term.
// Compare sample, SimpsonPrefix and _transport in numpy_reference.py.

#ifndef LUT_ONLY

#ifdef FAST_VPROD_ON
#ifdef SH_ANGLE_BINS
struct __align__(16) ShRowPtr2 {
    const float *a, *b;
};

struct ShSpline {
    int knot;
    float w[4];
    __device__ explicit ShSpline(float angle) {
#if SH_SPLINE_TAPS == 3
        const float a = clip(angle, 0.f, (float)SH_ANGLE_BINS);
        knot = min(SH_ANGLE_BINS, (int)(a + 0.5f));
        const float d = a - (float)knot;
        const float hm = 0.5f - d, hp = 0.5f + d;
        w[0] = 0.5f * hm * hm;
        w[1] = fmaf(-d, d, 0.75f);
        w[2] = 0.5f * hp * hp;
        w[3] = 0.f;
#else
        static_assert(SH_SPLINE_TAPS == 4, "E_SH_SPLINE_TAPS");
        knot = min(SH_ANGLE_BINS - 1, max(0, (int)angle));
        const float t = clip(angle - knot, 0.f, 1.f), u = 1.f - t;
        w[0] = u * u * u / 6.f;
        w[1] = (4.f + t * t * (3.f * t - 6.f)) / 6.f;
        w[2] = (4.f + u * u * (3.f * u - 6.f)) / 6.f;
        w[3] = t * t * t / 6.f;
#endif
    }
};

// One geometry lane locates four source rows for interpolation by the wavelength lanes.
struct __align__(16) ShFootprint {
    const float *row[4];
    float phi_w[4];
};

#if K_PHASE == 2
// A missing corner in a partially visited pair contributes zero at every wavelength.
static __device__ const float sh_zero_stencil[((SH_SPLINE_TAPS - 1) * SH_NODES + SH_SPLINE_TAPS) * FAST_WAVE_STRIDE] = {};
#endif

__device__ __forceinline__ void sh_footprint(ShFootprint &out, const SlimPoint &pt, float node_h,
                                             const float *const *cells, int theta_knot, float angle) {
    const ShSpline phi(angle);
    const int offset = (theta_knot * SH_NODES + phi.knot) * FAST_WAVE_STRIDE;
    const bool out_sup = outside_support(node_h, false);
#if K_PHASE == 2
    // Only queries filter individual cells. Keep empty pairs null so the consumer skips them.
#pragma unroll
    for (int c = 0; c < 4; c += 2) {
        const float *a = out_sup ? nullptr : cells[pt.cell[c]];
        const float *b = out_sup ? nullptr : cells[pt.cell[c + 1]];
        const float *missing = (a || b) ? sh_zero_stencil : nullptr;
        out.row[c] = a ? a + offset : missing;
        out.row[c + 1] = b ? b + offset : missing;
    }
#else
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float *table = out_sup ? nullptr : cells[pt.cell[c]];
        out.row[c] = table ? table + offset : nullptr;
    }
#endif
    out.phi_w[0] = phi.w[0];
    out.phi_w[1] = phi.w[1];
    out.phi_w[2] = phi.w[2];
    out.phi_w[3] = phi.w[3];
}

__device__ __forceinline__ float sh_spline_row(const float *__restrict__ row, int w,
                                                const float4 &th_w, const float4 &pw) {
#if SH_SPLINE_TAPS == 3
    const float *r0 = row + w;
    float az0 = fmaf(pw.z, r0[2 * FAST_WAVE_STRIDE], fmaf(pw.y, r0[FAST_WAVE_STRIDE], pw.x * r0[0]));
    const float *r1 = r0 + SH_NODES * FAST_WAVE_STRIDE;
    float az1 = fmaf(pw.z, r1[2 * FAST_WAVE_STRIDE], fmaf(pw.y, r1[FAST_WAVE_STRIDE], pw.x * r1[0]));
    const float *r2 = r1 + SH_NODES * FAST_WAVE_STRIDE;
    float az2 = fmaf(pw.z, r2[2 * FAST_WAVE_STRIDE], fmaf(pw.y, r2[FAST_WAVE_STRIDE], pw.x * r2[0]));
    return fmaf(th_w.z, az2, fmaf(th_w.y, az1, th_w.x * az0));
#else
    const float theta[] = {th_w.x, th_w.y, th_w.z, th_w.w};
    float value = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float *r = row + j * (SH_NODES * FAST_WAVE_STRIDE) + w;
        float az = pw.x * r[0];
        az = fmaf(pw.y, r[FAST_WAVE_STRIDE], az);
        az = fmaf(pw.z, r[2 * FAST_WAVE_STRIDE], az);
        az = fmaf(pw.w, r[3 * FAST_WAVE_STRIDE], az);
        value = fmaf(theta[j], az, value);
    }
    return value;
#endif
}
#endif

#define FS_WARPS (FAST_THREADS / 32)
#define FS_BATCH FAST_BATCH
// Entry point sos_fast_slim, section 22.
//   Compiled when: LUT_ONLY undefined; FAST_VPROD_ON defined
//   Its section uses names of sections: 1 2 4 5 7 8 21
extern "C" __global__ void __launch_bounds__(FAST_THREADS, 5)
    sos_fast_slim(int cells, int nh, int nc, int nq, long long r0, int q0, int q1,
                  long long slim_base, const int64_t *__restrict__ cell_off,
                  const float *__restrict__ starts, const float *__restrict__ targets,
                  const float *__restrict__ dirs, const uint32_t *__restrict__ edge_off,
                  const PathEdge *__restrict__ edges, const uint16_t *__restrict__ lower,
                  const RayGeometry *__restrict__ ray_geometry, const int32_t *__restrict__ end_j,
                  const float *__restrict__ end_f, const float *__restrict__ end_col,
                  const uint8_t *__restrict__ hits, const float *__restrict__ gu,
                  const float *__restrict__ gw, const float *__restrict__ h,
                  const float *__restrict__ chi, const float *__restrict__ hr,
                  const float *__restrict__ ha, const float *__restrict__ ext,
                  const float *__restrict__ sun_h, int nsh, float height,
                  float mix, const float *__restrict__ src, const float *__restrict__ boundary,
                  const float *__restrict__ slim_aero, const float *__restrict__ profile_table,
                  int profile_mask, float air_surface, float *__restrict__ ray_rads
#ifdef STRATO
                  , const float *__restrict__ st_ext, const float *__restrict__ st_density,
                  const float *__restrict__ st_end_col, float st_center, float st_sigma, float st_norm
#endif
    ) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ float sh_ext[NCOMP + 1][FAST_WAVE_STRIDE];
    __shared__ uint32_t sh_live[4];
    __shared__ float sh_h[128], sh_chi[128], sh_hr[128];
#ifndef STRATO
    __shared__ float sh_ha[128];
#endif
    // Stage extinction, grid coordinates and layer masks once per block.
    for (int i = tid; i < NCOMP * FW; i += FAST_THREADS)
        sh_ext[i / FW][i % FW] = ext[i];
#ifdef STRATO
    if (tid < FW)
        sh_ext[NCOMP][tid] = st_ext[tid];
#endif
    if (nh <= 128 && tid < nh) {
        sh_h[tid] = h[tid];
        sh_hr[tid] = hr[tid];
#ifndef STRATO
        sh_ha[tid] = ha[tid];
#endif
    }
    if (nc <= 128 && tid < nc)
        sh_chi[tid] = chi[tid];
    if (warp == 0) {
        uint32_t m[4] = {~0u, ~0u, ~0u, ~0u};
        if (FW != 1 && nh <= 128) {
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int idx = lane + 32 * b;
                bool live = false;
                if (idx < nh) {
                    const float r = hr[idx];
                    live = ha[idx] > SKIP_TAU * r;
#ifdef STRATO
                    live = live || (st_density[idx] > SKIP_TAU * r);
#endif
                }
                m[b] = __ballot_sync(0xffffffffu, live);
            }
        }
        if (lane < 4)
            sh_live[lane] = m[lane];
    }
    __syncthreads();
    const float *__restrict__ h_grid = nh <= 128 ? sh_h : h;
    const float *__restrict__ chi_grid = nc <= 128 ? sh_chi : chi;
    const float *__restrict__ hr_grid = nh <= 128 ? sh_hr : hr;
#ifndef STRATO
    const float *__restrict__ ha_grid = nh <= 128 ? sh_ha : ha;
#else
    const float *__restrict__ ha_grid = ha;
#endif
    // Each warp now owns one ray. q is relative to the chunk starting at r0.
    const int q = q0 + (int)blockIdx.x * FS_WARPS + warp;
    if (q >= q1)
        return;
    const int64_t ray = r0 + q;
    const ProfileParams params{height, sun_h + nsh, profile_table, profile_mask, air_surface
#ifdef STRATO
                               , st_center, st_sigma, st_norm
#endif
    };
#ifdef LAYERED_AIR
    // The air of the current shell is set per piece; profile_at of ProfileParams returns it.
    ProfileParams profile = params;
#else
#if SLIM_FASTMATH
    const FastProfileParams profile{1.f / params.height, params.aer2, params.table, params.mask,
                                    1.f / params.air_surface, params.st_center,
                                    1.f / params.st_sigma, 1.f / params.st_norm};
#else
    const ProfileParams &profile = params;
#endif
#endif
    int cell = 0;
    if (lane == 0) {
        int lo = 0, hi = cells - 1;
        while (lo < hi) {
            int mid = (lo + hi + 1) >> 1;
            if (cell_off[mid] <= ray)
                lo = mid;
            else
                hi = mid - 1;
        }
        cell = lo;
    }
    cell = __shfl_sync(0xffffffffu, cell, 0);
    const float *p = starts + 5 * (int64_t)cell, *d = dirs + 3 * ray;
#ifdef SH_ANGLE_BINS
    __shared__ float sh_phi[FS_WARPS][FS_BATCH];
    __shared__ ShFootprint sh_fp[FS_WARPS][FS_BATCH];
    __shared__ int sh_theta_knot[FS_WARPS];
    alignas(16) __shared__ float sh_theta_w[FS_WARPS][4];
    float *phi_knots = sh_phi[warp];
    const float st = sqrtf(fmaf(d[0], d[0], d[1] * d[1]));
    const bool has_st = st > 1e-12f;
    const float inv_st = has_st ? 1.f / st : 0.f;
    const float d0_n = d[0] * inv_st, d1_n = d[1] * inv_st;
    if (lane == 0) {
        const ShSpline th((float)(atan2f(st, d[2]) * (SH_ANGLE_BINS / PI)));
        sh_theta_knot[warp] = th.knot;
        sh_theta_w[warp][0] = th.w[0];
        sh_theta_w[warp][1] = th.w[1];
        sh_theta_w[warp][2] = th.w[2];
        sh_theta_w[warp][3] = th.w[3];
    }
#else
    float *phi_knots = nullptr;
    const bool has_st = false;
    const float d0_n = 0.f, d1_n = 0.f;
#endif
    constexpr int MP_ST = NCOMP;
    constexpr int MP_DT = ProfilePolicy::strato ? (NCOMP + 1) : NCOMP;
    __shared__ SlimPoint sh_pts[FS_WARPS][FS_BATCH];
    __shared__ float sh_mp[FS_WARPS][FS_BATCH + 1][MP_DT + 1];
    __shared__ float sh_B[FS_WARPS][9];
    alignas(16) __shared__ float sh_rc[FS_WARPS][8];
    float *B = sh_B[warp];
    float *pu = sh_rc[warp];
    float *dl = sh_rc[warp] + 4;
    if (lane == 0) {
        const float *target = targets + 9 * cell;
        for (int j = 0; j < 3; ++j) {
            float x = 0.f;
            for (int k = 0; k < 3; ++k)
                x = fmaf(target[3 * k + j], d[k], x);
            dl[j] = (float)x;
        }
        // Factor the transverse projector out of every sample-frame rotation.
        for (int k = 0; k < 3; ++k)
            for (int row = 0; row < 3; ++row)
                B[3 * k + row] = fmaf(-dl[row], d[k], target[3 * k + row]);
        pu[0] = fmaf(-dl[0], dl[0], 1.f);
        pu[1] = fmaf(-dl[1], dl[1], 1.f);
        pu[2] = fmaf(-dl[2], dl[2], 1.f);
        pu[3] = -dl[0] * dl[2];
    }
    __syncwarp();
    const int half = lane >> 4, w = lane & 15;
    const float gu_l = (lane < nq && nq <= 32) ? gu[lane] : 0.f;
    const float gw_l = (lane < nq && nq <= 32) ? gw[lane] : 0.f;
    float lane_rad[4] = {}, lane_rc[4] = {};
    float tau_lane = 0.f, tc_lane = 0.f;
    const uint32_t sb = edge_off[ray], se = edge_off[ray + 1];
#ifdef LAYERED_AIR
    // Every lane walks the shells of the warp's ray (Transport::integrate_segments, without the
    // solar cuts of first order).
    LayerWalk walk(air_layers(sun_h + nsh), p, d, ray_geometry[ray].pd,
                   ray_geometry[ray].tangent_gap, ray_geometry[ray].shells,
                   ray_geometry[ray].first_piece, false, lane);
#endif
    for (uint32_t seg = sb; slim_aero && seg + 1 < se; ++seg) {
        const float length = fabsf(edges[seg].signed_length);
        if (length <= 1e-8f)
            continue;
#ifdef LAYERED_AIR
        bool low = (lower[ray] >> (seg - sb)) & 1;
        bool last_stored = true;
        for (uint32_t later = seg + 1; later + 1 < se; later++)
            last_stored = last_stored && fabsf(edges[later].signed_length) <= 1e-8f;
        float piece_from, piece_length;
        int shell;
        while (walk.next(edges[seg + 1].t, last_stored, piece_from, piece_length, shell, low)) {
        profile.layer_air = walk.layers.air[shell];
        profile.layer_absorption = walk.layers.absorption ? walk.layers.absorption[shell] : -1.f;
        const PathSegment path = {low ? piece_from : piece_from + piece_length, piece_length,
                                  p[3], p[4], ray_geometry[ray], low,
                                  edges[seg].signed_length < 0.f};
#else
        const bool low = (lower[ray] >> (seg - sb)) & 1;
        const PathSegment path = path_segment(p, ray_geometry[ray], edges + seg, low);
#endif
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
        const float pa_st = __shfl_sync(0xffffffffu, end_st, 0);
        const float pb_st = __shfl_sync(0xffffffffu, end_st, 1);
        if (lane < TW) {
            float ba = 0.f, bb = 0.f;
#pragma unroll
            for (int k = 0; k < NCOMP; ++k) {
                const float ek = sh_ext[k][lane];
                ba = fmaf(pa[k], ek, ba);
                bb = fmaf(pb[k], ek, bb);
            }
            if constexpr (ProfilePolicy::strato) {
                const float est = sh_ext[NCOMP][lane];
                ba = fmaf(pa_st, est, ba);
                bb = fmaf(pb_st, est, bb);
            }
            sp_b = ba;
            seg_be = bb;
        }
        const float seg_tau = __shfl_up_sync(0xffffffffu, tau_lane - tc_lane, 16);
        // Build a batch of nodes and midpoint profiles for the Simpson panels.
        for (int step0 = 0; step0 < nq; step0 += FS_BATCH) {
            const int nb = min(FS_BATCH, nq - step0);
            __syncwarp();  // every lane has finished reading the previous sh_pts/sh_mp batch
            const bool is_last = (step0 + nb == nq);
            const NodeWeights node =
                quadrature_node(step0 + lane, nq, lane < nb, gu, gw, gu_l, gw_l);
            float tk = 0.f, node_h = 0.f;
            if (lane < nb) {
                SlimPoint &pt = sh_pts[warp][lane];
                tk = point_slim(pt, p, d, B, path,
                                node.u, node.w, h_grid, nh, chi_grid, nc, d0_n, d1_n, has_st, phi_knots, lane, node_h);
                // Incorporate isotropic mixing in the linear map once per
                // geometric sample. Its diagonal trace drives the corner log blend.
                const float mix_iso = (1.f - mix) * (1.f / 3.f);
#pragma unroll
                for (int comp = 0; comp < 4; ++comp) {
#pragma unroll
                    for (int k = 0; k < 4; ++k)
                        pt.T[4 * comp + k] = fmaf(mix, pt.T[4 * comp + k], k < 3 ? mix_iso * pu[comp] : 0.f);
                }
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    pt.trace[k] = (pt.T[k] + pt.T[4 + k]) + pt.T[8 + k];
                const int ir0 = pt.ir;
#ifdef LAYERED_AIR
                // The air of the emitting point's shell; the tensor rows carry no density.
                pt.dens[0] = pt.dens[1] = support_value(node_h, profile.layer_air, true);
#else
                pt.dens[0] = support_value(node_h, hr_grid[ir0], true);
                pt.dens[1] = support_value(node_h, hr_grid[ir0 + 1], true);
#endif
                if constexpr (!TransportPolicy::combined_sh) {
                    pt.dens[2] = 0.5f * ha_grid[ir0];
                    pt.dens[3] = 0.5f * ha_grid[ir0 + 1];
                } else {
                    pt.dens[2] = 0.f;
                    pt.dens[3] = 0.f;
                }
#ifndef SH_ANGLE_BINS
                const bool in_aer_sup = !outside_support(node_h, false);
                const int l0 = in_aer_sup && (FW == 1 || nh > 128 || ((sh_live[ir0 >> 5] >> (ir0 & 31)) & 1u));
                const int l1 = in_aer_sup &&
                               (FW == 1 || nh > 128 || ((sh_live[(ir0 + 1) >> 5] >> ((ir0 + 1) & 31)) & 1u));
                pt.ir = l0 | (l1 << 1);
#endif
            }
#ifdef SH_ANGLE_BINS
            if (lane < nb)
                sh_footprint(sh_fp[warp][lane], sh_pts[warp][lane], node_h,
                             (const float *const *)slim_aero, sh_theta_knot[warp], phi_knots[lane]);
#endif
            float prev_t = __shfl_up_sync(0xffffffffu, tk, 1);
            if (lane == 0)
                prev_t = sp_t;
            float curr_t = tk;
            if (is_last && lane == nb)
                curr_t = path.end();
            const int n_panels = nb + (is_last ? 1 : 0);
            float mid_h = 0.f;
            if (lane < n_panels) {
                mid_h = path.height((prev_t + curr_t) * .5f);
                sh_mp[warp][lane][MP_DT] = path.width(prev_t, curr_t) * (1.f / 6.f);
            }
            const float mid_h_hi = __shfl_up_sync(0xffffffffu, mid_h, 16);
            const bool do_node = lane < nb;
            const bool do_mid = lane >= 16 && (lane - 16) < n_panels;
            if (do_node || do_mid) {
                float pr_tmp[NCOMP], pst_tmp = 0.f;
                profile_at(do_node ? node_h : mid_h_hi, profile, pr_tmp, pst_tmp);
                if (do_node) {
#pragma unroll
                    for (int k = 0; k < NCOMP; ++k)
                        sh_pts[warp][lane].prof[k] = pr_tmp[k];
                    sh_pts[warp][lane].st_prof = pst_tmp;
                } else {
                    const int mi = lane - 16;
#pragma unroll
                    for (int k = 0; k < NCOMP; ++k)
                        sh_mp[warp][mi][k] = pr_tmp[k];
                    if constexpr (ProfilePolicy::strato)
                        sh_mp[warp][mi][MP_ST] = pst_tmp;
                }
            }
            sp_t = __shfl_sync(0xffffffffu, tk, nb - 1);
            __syncwarp();
            // A half warp owns alternate nodes. Sum its short batch locally
            // before the compensated ray sum, so odd nodes need no per-node exchange.
            float batch_rad[4] = {};
            for (int bi = 0; bi < nb; bi += 2) {
                const bool has_odd = (bi + 1 < nb);
                const int my_bi = (half && has_odd) ? (bi + 1) : bi;
                const bool active = (w < TW) && (half == 0 || has_odd);
                const SlimPoint &pt = sh_pts[warp][my_bi];
                float lane_val[4] = {};
                // Base 2 for the PTX exponential, natural log for the FP32 expf path.
                float log_scale = 0.f;
                float bk = 0.f, bm = 0.f;
                const float dt6 = sh_mp[warp][my_bi][MP_DT];
                if (active) {
                    float aero_pre[4] = {};
#ifdef SH_ANGLE_BINS
                    {
                        const ShFootprint &fp = sh_fp[warp][my_bi];
                        const ShRowPtr2 rp0 = *(const ShRowPtr2 *)fp.row;
                        const ShRowPtr2 rp1 = *(const ShRowPtr2 *)(fp.row + 2);
                        const bool live0 = rp0.a != nullptr, live1 = rp1.a != nullptr;
                        if (live0 || live1) {
                            const float4 th_w = *(const float4 *)sh_theta_w[warp];
                            const float4 pw = *(const float4 *)fp.phi_w;
                            if (live0) {
                                aero_pre[0] = sh_spline_row(rp0.a, w, th_w, pw);
                                aero_pre[1] = sh_spline_row(rp0.b, w, th_w, pw);
                            }
                            if (live1) {
                                aero_pre[2] = sh_spline_row(rp1.a, w, th_w, pw);
                                aero_pre[3] = sh_spline_row(rp1.b, w, th_w, pw);
                            }
                        }
                    }
#else
#ifdef LAYERED_AIR
                    // No aerosol and no point records: the pieces of a ray have no stored number.
#else
                    const int live_flags = pt.ir;
                    const bool live0 = (live_flags & 1) != 0, live1 = (live_flags & 2) != 0;
                    const int64_t pt_slot = (int64_t)(seg - ray) * nq + (step0 + my_bi) - slim_base;
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if ((c < 2) ? live0 : live1)
                            aero_pre[c] = slim_aero[(pt_slot * 4 + c) * AERO_W + w];
                    }
#endif
#endif
                    const float4 puv = *(const float4 *)pu;
                    const float trace_p = (puv.x + puv.y) + puv.z;
                    float weighted_rm[4] = {}, aerosol = 0.f;
                    float lane_log = 0.f, lane_wg = 0.f, lane_am = 0.f;
#if SLIM_FASTMATH
                    float lane_exp = 0.f;
#endif
                    {
                        const int4 cells4 = *(const int4 *)pt.cell;
                        const int cc_arr[4] = {cells4.x, cells4.y, cells4.z, cells4.w};
                        const float4 swv = *(const float4 *)pt.sw;
                        const float sw_arr[4] = {swv.x, swv.y, swv.z, swv.w};
                        const float4 dv = *(const float4 *)pt.dens;
                        const float4 trv = *(const float4 *)pt.trace;
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            const float corner_sw = sw_arr[c];
                            const float density = c < 2 ? dv.x : dv.y;
                            const float weight = density * corner_sw;
#if K_PHASE == 2 && !defined(SH_ANGLE_BINS)
                            float rm[4];
#pragma unroll
                            for (int k = 0; k < 4; ++k)
                                rm[k] = src[((int64_t)cc_arr[c] * TransportPolicy::source_rows + k) * FW + w];
#else
                            const int64_t slot = (int64_t)cc_arr[c] * FAST_WAVE_STRIDE + w;
                            const float4 v = ((const float4 *)src)[slot];
                            const float rm[4] = {v.x, v.y, v.z, v.w};
#endif
#pragma unroll
                            for (int k = 0; k < 4; ++k)
                                weighted_rm[k] = fmaf(weight, rm[k], weighted_rm[k]);
                            const float aero_half = TransportPolicy::combined_sh
                                ? (0.5f * aero_pre[c]) : (aero_pre[c] * (c < 2 ? dv.z : dv.w));
                            aerosol = fmaf(corner_sw, aero_half, aerosol);
                            float tr = trv.x * rm[0];
                            tr = fmaf(trv.y, rm[1], tr);
                            tr = fmaf(trv.z, rm[2], tr);
                            tr = fmaf(trv.w, rm[3], tr);
                            const float trace = fmaf(density, tr, aero_half * trace_p);
                            const bool good = trace >= TRACE_MIN;
                            if (good) {
#if SLIM_FASTMATH
                                const int bits = __float_as_int(trace);
                                const int e = (bits >> 23) - 127;
                                const float m = __int_as_float((bits & 0x007fffff) | 0x3f800000);
                                lane_exp = fmaf(corner_sw, (float)e, lane_exp);
                                lane_log = fmaf(corner_sw, __log2f(m), lane_log);
#else
                                lane_log = fmaf(corner_sw, slim_logf(trace), lane_log);
#endif
                                lane_wg += corner_sw;
                                lane_am = fmaf(corner_sw, trace, lane_am);
                            }
                        }
                    }
                    const float pu_arr[4] = {puv.x, puv.y, puv.z, puv.w};
#pragma unroll
                    for (int comp = 0; comp < 4; ++comp) {
                        const float4 tv = *(const float4 *)(pt.T + 4 * comp);
                        float rot = tv.x * weighted_rm[0];
                        rot = fmaf(tv.y, weighted_rm[1], rot);
                        rot = fmaf(tv.z, weighted_rm[2], rot);
                        rot = fmaf(tv.w, weighted_rm[3], rot);
                        lane_val[comp] = fmaf(aerosol, pu_arr[comp], rot);
                    }
                    const bool ok = lane_wg > 0.f && lane_am >= TRACE_MIN;
                    if (ok) {
                        const float avg = lane_am / lane_wg;
#if SLIM_FASTMATH
                        const int ab = __float_as_int(avg);
                        const int ae = (ab >> 23) - 127;
                        const float am = __int_as_float((ab & 0x007fffff) | 0x3f800000);
                        log_scale = fmaf(-lane_wg, (float)ae, lane_exp) + fmaf(-lane_wg, __log2f(am), lane_log);
#else
                        log_scale = fmaf(-lane_wg, slim_logf(avg), lane_log);
#endif
                    }
#pragma unroll
                    for (int k = 0; k < NCOMP; ++k) {
                        const float ek = sh_ext[k][w];
                        bk = fmaf(pt.prof[k], ek, bk);
                        bm = fmaf(sh_mp[warp][my_bi][k], ek, bm);
                    }
#ifdef STRATO
                    const float est = sh_ext[NCOMP][w];
                    bk = fmaf(pt.st_prof, est, bk);
                    bm = fmaf(sh_mp[warp][my_bi][MP_ST], est, bm);
#endif
                }
                const float bk_even = __shfl_up_sync(0xffffffffu, bk, 16);
                if (half == 0 && w < TW)
                    sp_acc = fmaf(dt6, fmaf(4.f, bm, sp_b + bk), sp_acc);
                const float acc_even = __shfl_up_sync(0xffffffffu, sp_acc, 16);
                float my_acc = sp_acc;
                if (half == 1 && active)
                    my_acc = fmaf(dt6, fmaf(4.f, bm, bk_even + bk), acc_even);
                const float acc_odd = __shfl_down_sync(0xffffffffu, my_acc, 16);
                const float bk_odd = __shfl_down_sync(0xffffffffu, bk, 16);
                if (half == 0 && w < TW) {
                    sp_acc = has_odd ? acc_odd : sp_acc;
                    sp_b = has_odd ? bk_odd : bk;
                }
                if (active) {
#if SLIM_FASTMATH
                    float att_exp;
                    asm("ex2.approx.ftz.f32 %0, %1;"
                        : "=f"(att_exp)
                        : "f"(fmaf(-(seg_tau + my_acc), 1.4426950408889634f, log_scale)));
                    const float lane_att = pt.ds * att_exp;
                    const float lane_scale = 1.f;
#else
                    // Exact path: combine exponentials when well above FP32 underflow;
                    // otherwise keep separate exponentials so a normal contribution is never lost.
                    const float total_exp = log_scale - (seg_tau + my_acc);
                    float lane_att, lane_scale;
                    if (total_exp > -85.f && total_exp <= 0.f) {
                        lane_att = pt.ds * slim_expf_neg(total_exp);
                        lane_scale = 1.f;
                    } else {
                        lane_scale = expf(log_scale);
                        lane_att = pt.ds * expf(-(seg_tau + my_acc));
                    }
#endif
#pragma unroll
                    for (int k = 0; k < 4; ++k)
                        batch_rad[k] = fmaf(lane_val[k] * lane_scale, lane_att, batch_rad[k]);
                }
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float odd = __shfl_down_sync(0xffffffffu, batch_rad[k], 16);
                if (lane < TW)
                    kah(lane_rad[k], lane_rc[k], batch_rad[k] + odd);
            }
            if (is_last && lane < TW) {
                float bm_end = 0.f;
#pragma unroll
                for (int k = 0; k < NCOMP; ++k)
                    bm_end = fmaf(sh_mp[warp][nb][k], sh_ext[k][lane], bm_end);
#ifdef STRATO
                bm_end = fmaf(sh_mp[warp][nb][MP_ST], sh_ext[NCOMP][lane], bm_end);
#endif
                sp_acc = fmaf(sh_mp[warp][nb][MP_DT], fmaf(4.f, bm_end, sp_b + seg_be), sp_acc);
                kah(tau_lane, tc_lane, sp_acc);
            }
        }
#ifdef LAYERED_AIR
        }
#endif
    }
    // Add the attenuated boundary term before publishing the ray.
    if constexpr (K_BOUNDARY) {
        if (lane < TW) {
            const int j = end_j[ray];
            const float f = end_f[ray];
            float e = fmaf(f, (float)boundary[(j + 1) * FW + lane], (1.f - f) * (float)boundary[j * FW + lane]);
            float od = 0.f;
#pragma unroll
            for (int k = 0; k < NCOMP; ++k)
                od = fmaf(end_col[NCOMP * ray + k], sh_ext[k][lane], od);
#ifdef STRATO
            od = fmaf(st_end_col[ray], sh_ext[NCOMP][lane], od);
#endif
            e *= expf(-od) * (float)hits[ray];
#pragma unroll
            for (int k = 0; k < 4; ++k)
                lane_rad[k] = fmaf(0.5f * e, pu[k], lane_rad[k]);
        }
    }
    if (lane < TW) {
        float4 *dst = (float4 *)(ray_rads + (ray - r0) * (4 * TW) + 4 * lane);
        *dst = make_float4(lane_rad[0], lane_rad[1], lane_rad[2], lane_rad[3]);
    }
}
#endif
#endif // !LUT_ONLY
