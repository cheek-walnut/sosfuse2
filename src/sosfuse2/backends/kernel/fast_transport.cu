// ---- Fast warm producers ----
// Read FastTransport in sh_layout.py for the direct and angular layouts.
// The producer supplies corner values to sos_fast_slim, which writes one radiance row per ray.
// Compare the SH source with _transport in numpy_reference.py.

#ifndef LUT_ONLY

#ifdef FAST_VPROD_ON
__device__ __forceinline__ float sh_coefficient(const float *src, int cell, int k, int w) {
    if constexpr (K_PHASE == 2 && TransportPolicy::combined_sh) {
        const float2 pair = warm_sh_pair(src, cell, w, k);
        return (w & 1) ? pair.y : pair.x;
    }
    return src[((int64_t)cell * K + k) * FAST_WAVE_STRIDE + w];
}

#if K_PHASE == 2 && !defined(SH_ANGLE_BINS)
// Contract only the directions sampled by a small bundle. A block owns one
// ray corner and reuses its polar amplitudes over consecutive nodes of a cell.
// Entry point sh_query_ray, section 21.
//   Compiled when: LUT_ONLY undefined; FAST_VPROD_ON defined; K_PHASE == 2 and SH_ANGLE_BINS
//     undefined
//   Its section uses names of sections: 1 2 3 4 7 8 19 20
extern "C" __global__ void sh_query_ray(int64_t r0, int64_t base, int nq, int nc,
                                       const uint32_t *edge_off, const float *dirs,
                                       const float *aa, const float *bb, const float *dd,
                                       const int2 *points, const float *src_sh, float *aero) {
    const int tid = threadIdx.x, corner = blockIdx.y;
    const int64_t ray = r0 + blockIdx.x;
    const float *d = dirs + 3 * ray;
    __shared__ float y[K], amplitude[SH_L + 1][FAST_WAVE_STRIDE];
    if (tid < 32)
        sh_basis(d[2], hypotf(d[0], d[1]), tid, y, aa, bb, dd);
    __syncthreads();
    const int begin = (int)(((int64_t)edge_off[ray] - ray) * nq - base);
    const int end = (int)(((int64_t)edge_off[ray + 1] - ray - 1) * nq - base);
    for (int q = begin; q < end;) {
        const int lower_cell = points[q].x;
        int next = q + 1;
        while (next < end && points[next].x == lower_cell)
            ++next;
        if (lower_cell >= 0) {
            const int cell = lower_cell + (corner / 2) * nc + (corner & 1);
            for (int i = tid; i < (SH_L + 1) * FAST_WAVE_STRIDE; i += blockDim.x) {
                const int m = i / FAST_WAVE_STRIDE, w = i % FAST_WAVE_STRIDE;
                float sum = 0.f;
                for (int l = m; l <= SH_L; ++l) {
                    const int k = ix(l, m);
                    sum += y[k] * sh_coefficient(src_sh, cell, k, w);
                }
                amplitude[m][w] = sum;
            }
            __syncthreads();
            for (int node = q + tid / FAST_WAVE_STRIDE; node < next; node += blockDim.x / FAST_WAVE_STRIDE) {
                const int w = tid % FAST_WAVE_STRIDE;
                const float cp = __int_as_float(points[node].y);
                float prev = 1.f, cm = cp, sum = amplitude[0][w] + cp * amplitude[1][w];
#pragma unroll
                for (int m = 2; m <= SH_L; ++m) {
                    const float c = (2.f * cp) * cm - prev;
                    sum += c * amplitude[m][w];
                    prev = cm;
                    cm = c;
                }
                aero[((int64_t)node * 4 + corner) * AERO_W + w] = sum;
            }
            __syncthreads();
        }
        q = next;
    }
}
#endif
// Build point-to-cell records per chunk and integrate the Simpson prefix in the ray consumer.
// Entry point vp_c0cp_chunk, section 21.
//   Compiled when: LUT_ONLY undefined; FAST_VPROD_ON defined
//   Its section uses names of sections: 1 2 3 4 7 8 19 20
extern "C" __global__ void __launch_bounds__(FAST_THREADS)
    vp_c0cp_chunk(int cells, int nh, int nc, int nq, long long r0, int nray, long long base,
                  const int64_t *cell_off, const float *starts, const float *dirs,
                  const uint32_t *edge_off, const PathEdge *edges, const uint16_t *lower, const RayGeometry *ray_geometry,
                  const float *gu, const float *h, const float *chi, const float *hr,
                  const float *ha, int2 *c0cp
#ifdef STRATO
                  , const float *st_density
#endif
    ) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int q = (int)blockIdx.x * (FAST_THREADS / 32) + warp;
    if (q >= nray)
        return;
    const int64_t ray = r0 + q;
    unsigned long long live_a = ~0ull, live_a_hi = ~0ull;
    if (FW != 1 && nh <= 128) {
        bool la[4] = {};
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int idx = lane + 32 * b;
            if (idx < nh) {
                const float r = hr[idx];
                bool live = ha[idx] > SKIP_TAU * r;
#ifdef STRATO
                live = live || (st_density[idx] > SKIP_TAU * r);
#endif
                la[b] = live;
            }
        }
        const uint32_t m0 = __ballot_sync(0xffffffffu, la[0]);
        const uint32_t m1 = __ballot_sync(0xffffffffu, la[1]);
        const uint32_t m2 = __ballot_sync(0xffffffffu, la[2]);
        const uint32_t m3 = __ballot_sync(0xffffffffu, la[3]);
        live_a = (unsigned long long)m0 | ((unsigned long long)m1 << 32);
        live_a_hi = (unsigned long long)m2 | ((unsigned long long)m3 << 32);
    }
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
    const float st = hypotf(d[0], d[1]);
    const float gu_l = (lane < nq && nq <= 32) ? gu[lane] : 0.f;
    const uint32_t sb = edge_off[ray], se = edge_off[ray + 1];
    for (uint32_t seg = sb; seg + 1 < se; ++seg) {
        const float length = fabsf(edges[seg].signed_length);
        const int64_t slot0 = (int64_t)(seg - ray) * nq - base;
        if (length <= 1e-8f) {
            for (int step = lane; step < nq; step += 32)
                c0cp[slot0 + step] = make_int2(-1, 0);
            continue;
        }
        const bool low = (lower[ray] >> (seg - sb)) & 1;
        const PathSegment path = path_segment(p, ray_geometry[ray], edges + seg, low);
        for (int step0 = 0; step0 < nq; step0 += 32) {
            const int step = step0 + lane;
            if (step < nq) {
                const float u = (nq <= 32) ? gu_l : gu[step];
                const PathCell sample = path_cell(p, d, path, u, h, nh, chi, nc);
                const float sh = sample.point.h, cx = sample.point.cx, sx = sample.point.sx;
                const int ir = sample.ir, j = sample.j;
                const bool any_live =
                    !outside_support(sh, false) &&
                    (FW != 1 && nh <= 128 ? (layer_live(live_a, live_a_hi, ir) ||
                                             layer_live(live_a, live_a_hi, ir + 1))
                                          : true);
                if (!any_live) {
                    c0cp[slot0 + step] = make_int2(-1, 0);
                } else {
                    const float cp =
                        st > 1e-12f ? clip((d[0] * cx + d[1] * sx) / st, -1.f, 1.f) : 1.f;
                    c0cp[slot0 + step] = make_int2(ir * nc + j, __float_as_int(cp));
                }
            }
        }
    }
}

#ifdef VP_STAGE_PLANE
__device__ __forceinline__ void vp_load_plane(float2 *plane, const float2 *source, int tid) {
    constexpr int pairs = FAST_WAVE_STRIDE / 2;
    for (int i = tid; i < K * pairs; i += blockDim.x)
        vp_copy8(plane + i, source + i);
}
__device__ __forceinline__ void vp_contract_pair(const float2 *plane, const float *y, int pair,
                                                bool live, float (&a)[SH_L + 1][2]) {
#pragma unroll
    for (int m = 0; m <= SH_L; ++m) {
        a[m][0] = 0.f;
        a[m][1] = 0.f;
    }
    if (live) {
#pragma unroll
        for (int l = 0; l <= SH_L; ++l) {
#pragma unroll
            for (int m = 0; m <= l; ++m) {
                const int k = ix(l, m);
                const float basis = y[k];
                const float2 c = plane[k * (FAST_WAVE_STRIDE / 2) + pair];
                a[m][0] += basis * c.x;
                a[m][1] += basis * c.y;
            }
        }
    }
}
__device__ __forceinline__ void vp_record_pair(int sl, float cp, bool live,
                                              const float (&a)[SH_L + 1][2], int pair,
                                              float *aero) {
    float2 *out = (float2 *)(aero + (int64_t)sl * AERO_W + 2 * pair);
    if (!live) {
        *out = float2{0.f, 0.f};
        return;
    }
    float s0 = a[0][0], s1 = a[0][1];
    s0 += cp * a[1][0];
    s1 += cp * a[1][1];
    float cm0 = 1.f, cm1 = cp;
    const float cp2 = 2.f * cp;
#pragma unroll
    for (int m = 2; m <= SH_L; ++m) {
        const float cm2 = cp2 * cm1 - cm0;
        s0 += cm2 * a[m][0];
        s1 += cm2 * a[m][1];
        cm0 = cm1;
        cm1 = cm2;
    }
    *out = float2{s0, s1};
}
__device__ __forceinline__ void vp_publish_pairs(int begin, int end, bool live,
                                                const int *rec_slot, const int2 *c0cp,
                                                const float (&a)[SH_L + 1][2], int pair,
                                                float *aero) {
    for (int rb = begin; rb < end; rb += 8) {
        const int count = min(8, end - rb);
        int slot[8], cp[8];
#pragma unroll
        for (int i = 0; i < 8; ++i)
            slot[i] = i < count ? rec_slot[rb + i] : 0;
#pragma unroll
        for (int i = 0; i < 8; ++i)
            cp[i] = (live && i < count) ? c0cp[slot[i] >> 2].y : 0;
#pragma unroll
        for (int i = 0; i < 8; ++i)
            if (i < count)
                vp_record_pair(slot[i], __int_as_float(cp[i]), live, a, pair, aero);
    }
}

// Entry point sos_vprod_direct, section 21.
//   Compiled when: LUT_ONLY undefined; FAST_VPROD_ON defined; VP_STAGE_PLANE defined
//   Its section uses names of sections: 1 2 3 4 7 8 19 20
extern "C" __global__ void __launch_bounds__(FAST_THREADS)
    sos_vprod_direct(const int *blk, const int *vis_rbeg, const int *vis_ray, const int *rec_slot,
                  const int2 *c0cp, const float *yb, const float *src_sh, const float *hr,
                  const float *ha, int nh, int nc, float *aero
#ifdef STRATO
                  , const float *st_density
#endif
    ) {
    extern __shared__ float2 staged_plane[];
    __shared__ float vp_y[VP_VISITOR_TILE * K];
    const int b = blockIdx.x, cell = blk[3 * b], v0 = blk[3 * b + 1], v1 = blk[3 * b + 2];
    const int tid = threadIdx.x, vl = tid / VP_PAIR_LANES, pair = tid % VP_PAIR_LANES,
              lane = tid & 31, wp = tid >> 5,
              nwp = (int)blockDim.x >> 5;
    constexpr int pairs = FAST_WAVE_STRIDE / 2;
    const float2 *source = (const float2 *)src_sh + (int64_t)cell * K * pairs;
    const float2 *plane = VP_STAGE_PLANE ? staged_plane : source;
    const int ir = cell / nc;
    bool live = FW == 1 || nh > 128 || ha[ir] > SKIP_TAU * hr[ir];
#ifdef STRATO
    live = live || (nh <= 128 && st_density[ir] > SKIP_TAU * hr[ir]);
#endif
    if (live) {
        if constexpr (VP_STAGE_PLANE)
            vp_load_plane(staged_plane, source, tid);
        if (v0 < v1)
            vp_fill(vp_y, yb, vis_ray, v0, min(VP_VISITOR_TILE, v1 - v0), lane, wp, nwp);
    }
    for (int tb = v0; tb < v1; tb += VP_VISITOR_TILE) {
        const int nv = min(VP_VISITOR_TILE, v1 - tb);
        if (live)
            vp_copy_wait();
        __syncthreads();
        const int v = tb + vl;
        int r0 = 0, r1 = 0;
        float a[SH_L + 1][2];
        if (vl < nv && pair < pairs) {
            r0 = vis_rbeg[v];
            r1 = vis_rbeg[v + 1];
            vp_contract_pair(plane, vp_y + vl * K, pair, live, a);
        }
        __syncthreads();
        if (live && tb + VP_VISITOR_TILE < v1)
            vp_fill(vp_y, yb, vis_ray, tb + VP_VISITOR_TILE, min(VP_VISITOR_TILE, v1 - tb - VP_VISITOR_TILE), lane,
                    wp, nwp);
        if (vl < nv && pair < pairs)
            vp_publish_pairs(r0, r1, live, rec_slot, c0cp, a, pair, aero);
    }
    if (live && v0 >= v1)
        vp_copy_wait();
}

#endif // VP_STAGE_PLANE

#ifdef SH_ANGLE_BINS
constexpr int SH_NODES = SH_ANGLE_BINS + 3;  // one ghost knot on either end
// Split the ragged matrix product by harmonic order. A column recurrence
// belongs to exactly one block, and its basis is shared by all wavelengths.
// Entry point sh_project, section 21.
//   Compiled when: LUT_ONLY undefined; FAST_VPROD_ON defined; SH_ANGLE_BINS defined
//   Its section uses names of sections: 1 2 3 4 7 8 19 20
extern "C" __global__ void __launch_bounds__(256)
    sh_project(int cells, long long ray_lo, const int64_t *__restrict__ cell_off,
               const float *__restrict__ targets, const float *__restrict__ dirs,
               const float *__restrict__ weights, const float *__restrict__ aa,
               const float *__restrict__ bb, const float *__restrict__ dd,
               const float *__restrict__ ray_rads, float albedo,
               float *__restrict__ moments, float *__restrict__ flux) {
    constexpr int groups = (K + 127) / 128 + 1;
    constexpr int columns = SH_L / groups + 1;
    constexpr int modes = 4 + columns * (SH_L + 1) - groups * columns * (columns - 1) / 2;
    constexpr int YSTRIDE = modes + ((modes & 1) ? 2 : 1);
    constexpr int RPAD = (TW + 3) & ~3;
    static_assert(columns <= 8 && modes <= 128, "E_SH_PROJECTION_TILE");
    const int group = blockIdx.x % groups, cell = blockIdx.x / groups, tid = threadIdx.x;
    if (cell >= cells)
        return;
    const int mi = tid & 127, w0 = (tid >> 7) * FLP_WAVES;
    int moment = -1, offset = group == 0 ? 4 : 0;
    if (mi < offset)
        moment = mi;
    for (int m = group; m <= SH_L; m += groups) {
        const int width = SH_L + 1 - m;
        if (mi >= offset && mi < offset + width)
            moment = 4 + ix(m + mi - offset, m);
        offset += width;
    }
    __shared__ float y[32][YSTRIDE], wg[32], sh_dd[SH_L + 1];
    alignas(16) __shared__ float rad[32][6 * RPAD];
    if (tid <= SH_L)
        sh_dd[tid] = dd[tid];
    if constexpr (RPAD > TW) {
        for (int i = tid; i < 32 * 6 * RPAD; i += 256) {
            if ((i % RPAD) >= TW)
                rad[i / (6 * RPAD)][i % (6 * RPAD)] = 0.f;
        }
    }
    __syncthreads();
    const float t02 = group == 0 ? targets[9 * cell + 2] : 0.f;
    const float t12 = group == 0 ? targets[9 * cell + 5] : 0.f;
    const float t22 = group == 0 ? targets[9 * cell + 8] : 0.f;
    const bool low_mom = moment < 4;
    const int rad_row_off = (low_mom ? moment : 4) * RPAD + w0;
    ProjectionSum acc[FLP_WAVES] = {}, ground{};
    const int rr = tid >> 3, column = tid & 7, m = group + groups * column;
    const int ym = (group == 0 ? 4 : 0) + column * (SH_L + 1 - group) - groups * column * (column - 1) / 2;
    const float s2m3 = m < SH_L ? sqrtf(fmaf(2.f, (float)m, 3.f)) : 0.f;
    const int64_t ce = cell_off[cell + 1];
    for (int64_t rb = cell_off[cell]; rb < ce; rb += 32) {
        const int nr = min((int64_t)32, ce - rb);
        if (rr < nr && m <= SH_L) {
            const float *d = dirs + 3 * (rb + rr);
            const float st = sqrtf(fmaf(d[0], d[0], d[1] * d[1]));
            const float mu = clip(d[2], -1.f, 1.f);
            const float cp = st > 1e-12f ? clip(d[0] / st, -1.f, 1.f) : 1.f;
            float c0 = 1.f, cm = cp, z0 = 0.28209479177387814f;
            for (int j = 1; j <= m; ++j) {
                z0 = (z0 * sh_dd[j]) * st;
                if (j > 1) {
                    const float next = fmaf(2.f * cp, cm, -c0);
                    c0 = cm;
                    cm = next;
                }
            }
            const float scale = m ? 1.4142135623730951f * cm : 1.f;
            y[rr][ym] = scale * z0;
            if (m < SH_L) {
                float z1 = (s2m3 * mu) * z0;
                y[rr][ym + 1] = scale * z1;
                for (int l = m + 2; l <= SH_L; ++l) {
                    const int k = ix(l, m);
                    const float z2 = fmaf(aa[k] * mu, z1, -(bb[k] * z0));
                    y[rr][ym + l - m] = scale * z2;
                    z0 = z1;
                    z1 = z2;
                }
            }
            if (group == 0 && column == 0) {
                const float dlz = fmaf(t22, d[2], fmaf(t12, d[1], t02 * d[0]));
                wg[rr] = weights[rb + rr] * fmaxf(0.f, dlz);
            }
        }
        if (group == 0) {
            __syncthreads();
            for (int i = tid; i < nr * TW; i += 256) {
                const int r = i / TW, w = i % TW;
                const float4 rv = ((const float4 *)ray_rads)[(rb + r - ray_lo) * TW + w];
                const float weight = weights[rb + r];
                const float trace = (rv.x + rv.y) + rv.z;
                rad[r][w] = rv.x * weight;
                rad[r][RPAD + w] = rv.y * weight;
                rad[r][2 * RPAD + w] = rv.z * weight;
                rad[r][3 * RPAD + w] = rv.w * weight;
                rad[r][4 * RPAD + w] = trace * weight;
                rad[r][5 * RPAD + w] = trace * wg[r];
            }
        } else {
            for (int i = tid; i < nr * TW; i += 256) {
                const int r = i / TW, w = i % TW;
                const float4 v = ((const float4 *)ray_rads)[(rb + r - ray_lo) * TW + w];
                rad[r][4 * RPAD + w] = ((v.x + v.y) + v.z) * weights[rb + r];
            }
        }
        __syncthreads();
        if (moment >= 0) {
            float part[FLP_WAVES] = {};
            if constexpr (FLP_WAVES == 8) {
                if (nr == 32) {
#pragma unroll 8
                    for (int r = 0; r < 32; ++r) {
                        const float factor = low_mom ? 1.f : y[r][mi];
                        const float *v = rad[r] + rad_row_off;
                        const float4 v0 = *(const float4 *)v;
                        const float4 v1 = *(const float4 *)(v + 4);
                        part[0] = fmaf(v0.x, factor, part[0]);
                        part[1] = fmaf(v0.y, factor, part[1]);
                        part[2] = fmaf(v0.z, factor, part[2]);
                        part[3] = fmaf(v0.w, factor, part[3]);
                        part[4] = fmaf(v1.x, factor, part[4]);
                        part[5] = fmaf(v1.y, factor, part[5]);
                        part[6] = fmaf(v1.z, factor, part[6]);
                        part[7] = fmaf(v1.w, factor, part[7]);
                    }
                } else {
                    for (int r = 0; r < nr; ++r) {
                        const float factor = low_mom ? 1.f : y[r][mi];
                        const float *v = rad[r] + rad_row_off;
                        const float4 v0 = *(const float4 *)v;
                        const float4 v1 = *(const float4 *)(v + 4);
                        part[0] = fmaf(v0.x, factor, part[0]);
                        part[1] = fmaf(v0.y, factor, part[1]);
                        part[2] = fmaf(v0.z, factor, part[2]);
                        part[3] = fmaf(v0.w, factor, part[3]);
                        part[4] = fmaf(v1.x, factor, part[4]);
                        part[5] = fmaf(v1.y, factor, part[5]);
                        part[6] = fmaf(v1.z, factor, part[6]);
                        part[7] = fmaf(v1.w, factor, part[7]);
                    }
                }
            } else {
                for (int r = 0; r < nr; ++r) {
                    const float factor = low_mom ? 1.f : y[r][mi];
                    const float *v = rad[r] + rad_row_off;
#pragma unroll
                    for (int q = 0; q < FLP_WAVES; ++q)
                        if (w0 + q < TW)
                            part[q] = fmaf(v[q], factor, part[q]);
                }
            }
#pragma unroll
            for (int q = 0; q < FLP_WAVES; ++q)
                acc[q].add(part[q]);
        }
        if (group == 0 && tid < TW) {
            float part = 0.f;
            for (int r = 0; r < nr; ++r)
                part += rad[r][5 * RPAD + tid];
            ground.add(part);
        }
        __syncthreads();
    }
    if (moment >= 0) {
#pragma unroll
        for (int q = 0; q < FLP_WAVES; ++q)
            if (w0 + q < TW)
                moments[((int64_t)cell * NMOM + moment) * TW + w0 + q] = acc[q].value();
    }
    if (group == 0 && tid < TW)
        flux[cell * FW + GW(tid)] = ground.value() * (albedo / PI);
}

// Each block synthesizes two adjacent polar knots across all azimuths for one live cell,
// halving global reads of src compared to one polar knot per block.
// Entry point sh_direction_table, section 21.
//   Compiled when: LUT_ONLY undefined; FAST_VPROD_ON defined; SH_ANGLE_BINS defined
//   Its section uses names of sections: 1 2 3 4 7 8 19 20
extern "C" __global__ void sh_direction_table(const int *owners, const float *src,
                                             const float *polar, const float *azimuth,
                                             float *table) {
    const int c = blockIdx.x, cell = owners[c], tp = blockIdx.y, tid = threadIdx.x;
    const int th0 = 2 * tp, th1 = th0 + 1;
    const bool has1 = th1 < SH_NODES;
    __shared__ float amp0[SH_L + 1][FAST_WAVE_STRIDE];
    __shared__ float amp1[SH_L + 1][FAST_WAVE_STRIDE];
    for (int i = tid; i < (SH_L + 1) * FAST_WAVE_STRIDE; i += blockDim.x) {
        const int m = i / FAST_WAVE_STRIDE, w = i % FAST_WAVE_STRIDE;
        float sum0 = 0.f, sum1 = 0.f;
        for (int l = m; l <= SH_L; ++l) {
            const int k = ix(l, m);
            const float s = sh_coefficient(src, cell, k, w);
            sum0 = fmaf(s, polar[th0 * K + k], sum0);
            if (has1)
                sum1 = fmaf(s, polar[th1 * K + k], sum1);
        }
        amp0[m][w] = sum0;
        amp1[m][w] = sum1;
    }
    __syncthreads();
    float *row0 = table + ((long long)c * SH_NODES + th0) * SH_NODES * FAST_WAVE_STRIDE;
    float *row1 = row0 + SH_NODES * FAST_WAVE_STRIDE;
    for (int i = tid; i < SH_NODES * FAST_WAVE_STRIDE; i += blockDim.x) {
        const int phi = i / FAST_WAVE_STRIDE, w = i % FAST_WAVE_STRIDE;
        float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
        for (int m = 0; m <= SH_L; ++m) {
            const float az = azimuth[phi * (SH_L + 1) + m];
            sum0 = fmaf(az, amp0[m][w], sum0);
            if (has1)
                sum1 = fmaf(az, amp1[m][w], sum1);
        }
        row0[i] = sum0;
        if (has1)
            row1[i] = sum1;
    }
}
#endif // SH_ANGLE_BINS
#endif // FAST_VPROD_ON
#endif // !LUT_ONLY
