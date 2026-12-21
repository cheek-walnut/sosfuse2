// ---- Column-record aerosol producer ----
// Read samples.cu for basis indexing and configuration.cu for AERO_W padding.
// The visitor list groups requests by source cell. See solve/ksplit.py for the producer launches.
// Compare the scattering contribution with _transport in numpy_reference.py.

#ifndef LUT_ONLY

#if (defined(SINV) && PROD_ON && defined(STRATO) && FW == 15 && !K_FIRST && SH_L <= 16) ||         \
    defined(FAST_VPROD_ON)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define VP_CP_ASYNC
#endif
__device__ __forceinline__ void vp_copy4(float *dst, const float *src) {
#ifdef VP_CP_ASYNC
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"((unsigned)__cvta_generic_to_shared(dst)),
        "l"(src)
        : "memory");
#else
    *dst = *src;
#endif
}
__device__ __forceinline__ void vp_copy8(float2 *dst, const float2 *src) {
#ifdef VP_CP_ASYNC
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"((unsigned)__cvta_generic_to_shared(dst)),
        "l"(src)
        : "memory");
#else
    *dst = *src;
#endif
}
__device__ __forceinline__ void
vp_copy_wait() { // commit this thread's copies and wait for all of them
#ifdef VP_CP_ASYNC
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::: "memory");
#endif
}
// y rows of visitors tb..tb+nv-1 (nv <= 32) into vy[j*K+k]: lane j reads visitor
// tb+j's ray once, each warp copies whole rows (warp-uniform j, coalesced k).
__device__ __forceinline__ void vp_fill(float *vy, const float *yb, const int *vis_ray, int tb,
                                        int nv, int lane, int wp, int nwp) {
    const int ray = lane < nv ? vis_ray[tb + lane] : 0;
    for (int j = wp; j < nv; j += nwp) {
        const float *src = yb + (int64_t)__shfl_sync(0xffffffffu, ray, j) * K;
        float *dst = vy + j * K;
        for (int k = lane; k < K; k += 32)
            vp_copy4(dst + k, src + k);
    }
}
// Entry point sos_vprod_y, section 22.
//   Compiled when: LUT_ONLY undefined; [SINV defined and PROD_ON and STRATO defined and FW == 15
//     and not K_FIRST and SH_L <= 16] or FAST_VPROD_ON defined
//   Its section uses names of sections: 1 2 3 8
extern "C" __global__ void __launch_bounds__(128)
    sos_vprod_y(int nray, const float *dirs, const float *aa, const float *bb,
                const float *dd, float *yout) {
    const int lane = threadIdx.x & 31,
              t = (int)blockIdx.x * ((int)blockDim.x >> 5) + ((int)threadIdx.x >> 5);
    if (t >= nray)
        return;
    const float *d = dirs + 3 * (int64_t)t;
    sh_basis(d[2], hypotf(d[0], d[1]), lane, yout + (int64_t)t * K, aa, bb, dd);
}
#endif

#if defined(SINV) && PROD_ON && defined(STRATO) && FW == 15 && !K_FIRST
#if SH_L <= 16
#define VP_TILE 32
// Stage 2 of one record for quad q (waves 4q..4q+3): cm recurrence from the record's cp, the fixed
// Butterfly over m, one float4 store into the AERO_W row (q=3, i=3 is the pad wave: its C
// column is zero, so it stores 0).
__device__ __forceinline__ void vp_record(int sl, float cp, bool live,
                                          const float (&a)[SH_L + 1][4], int q, float *aero) {
    float4 *out = (float4 *)(aero + (int64_t)sl * AERO_W +
                             4 * q); // 16 B aligned: AERO_W*4 B rows, quad q at +16q B
    if (!live) {
        *out = make_float4(0.f, 0.f, 0.f, 0.f);
        return;
    }
    float cm[33];
    cm[0] = 1;
    cm[1] = cp;
#pragma unroll
    for (int m = 2; m < 33; m++)
        cm[m] = (2.f * cp) * cm[m - 1] - cm[m - 2];
    const float c32t = 0.f; // SH_L<=16: no m=32 coefficient
    float res[4];           // quad 3, i=3 is the pad wave: its C column is zero, so it stores 0
#pragma unroll
    for (int i = 0; i < 4; i++) {
        float p[16];
#pragma unroll
        for (int j = 0; j < 16; j++) {
            // Ordinary products permit FMA contraction under --fmad=true; the reduction tree is
            // unchanged. VPROD/PROD agreement uses the numerical tolerance requirement, not
            // separate product rounding.
            float lo = (j <= SH_L) ? cm[j] * a[min(j, SH_L)][i] : 0.f;
            if (j == 0)
                lo += c32t;
            const float hi = (j + 16 <= SH_L) ? cm[j + 16] * a[min(j + 16, SH_L)][i] : 0.f;
            p[j] = lo + hi;
        }
#pragma unroll
        for (int j = 0; j < 8; j++)
            p[j] = p[j] + p[j + 8];
#pragma unroll
        for (int j = 0; j < 4; j++)
            p[j] = p[j] + p[j + 4];
        p[0] = p[0] + p[2];
        p[1] = p[1] + p[3];
        res[i] = p[0] + p[1];
    }
    *out = make_float4(res[0], res[1], res[2], res[3]);
}
__device__ __forceinline__ void vp_load_coefficients(float4 *plane, const float *src_sh, int cell,
                                                     int tid) {
    float *dst = (float *)plane;
    const float2 *src = (const float2 *)src_sh + (int64_t)cell * ((FW + 1) / 2) * KPAD;
    for (int i = tid; i < 8 * K; i += blockDim.x) {
        const int pair = i / K, k = i - pair * K;
        vp_copy8((float2 *)(dst + k * 16 + 2 * pair), src + pair * KPAD + k);
    }
}
__device__ __forceinline__ void vp_contract(const float4 *plane, const float *y, int quad,
                                            bool live, float (&a)[SH_L + 1][4]) {
#pragma unroll
    for (int m = 0; m <= SH_L; ++m) {
        a[m][0] = 0.f;
        a[m][1] = 0.f;
        a[m][2] = 0.f;
        a[m][3] = 0.f;
    }
    if (live) {
#pragma unroll
        for (int l = 0; l <= SH_L; ++l) {
#pragma unroll
            for (int m = 0; m <= l; ++m) {
                const int k = ix(l, m);
                const float basis = y[k];
                const float4 c = plane[k * 4 + quad];
                a[m][0] += basis * c.x;
                a[m][1] += basis * c.y;
                a[m][2] += basis * c.z;
                a[m][3] += basis * c.w;
            }
        }
    }
}
// Independent slot/cp loads precede each batch's stores; pad waves stay zero.
__device__ __forceinline__ void vp_publish_records(int begin, int end, bool live,
                                                   const int *rec_slot, const int2 *c0cp,
                                                   const float (&a)[SH_L + 1][4], int quad,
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
                vp_record(slot[i], __int_as_float(cp[i]), live, a, quad, aero);
    }
}

// Entry point sos_vprod, section 22.
//   Compiled when: LUT_ONLY undefined; SINV defined and PROD_ON and STRATO defined and FW == 15 and
//     not K_FIRST; SH_L <= 16
//   Its section uses names of sections: 1 2 3 8
extern "C" __global__ void __launch_bounds__(128)
    sos_vprod(const int *blk, const int *vis_rbeg, const int *vis_ray, const int *rec_slot,
              const int2 *c0cp, const float *yb, const float *src_sh, const float *hr,
              const float *ha, const float *st_density, int nh, int nc, float *aero) {
    __shared__ float4
        vp_c[K * 4]; // [k][wave quad]: combined SH plane of the block's cell (wave 15 = pad 0)
    __shared__ float
        vp_y[VP_TILE * K]; // y rows of the tile's visitors (row stride K: conflict-free for odd K)
    const int b = blockIdx.x, cell = blk[3 * b], v0 = blk[3 * b + 1], v1 = blk[3 * b + 2];
    const int tid = threadIdx.x, vl = tid >> 2, q = tid & 3, lane = tid & 31, wp = tid >> 5,
              nwp = (int)blockDim.x >> 5;
    bool live = true;
    if constexpr (TransportPolicy::thin_layers) {
        const int ir = cell / nc;
        if (nh <= 128) {  // same height range as Transport::initialize_layers and combined_coefficients
            const float r = hr[ir];
            live = (ha[ir] > SKIP_TAU * r) || (st_density[ir] > SKIP_TAU * r);
        }
    }
    if (live) {
        vp_load_coefficients(vp_c, src_sh, cell, tid);
        if (v0 < v1)
            vp_fill(vp_y, yb, vis_ray, v0, min(VP_TILE, v1 - v0), lane, wp, nwp);
    }
    for (int tb = v0; tb < v1; tb += VP_TILE) {
        const int nv = min(VP_TILE, v1 - tb);
        if (live)
            vp_copy_wait();
        __syncthreads();
        const int v = tb + vl;
        int r0 = 0, r1 = 0;
        float a[SH_L + 1][4];
        if (vl < nv) {
            r0 = vis_rbeg[v];
            r1 = vis_rbeg[v + 1];
            vp_contract(vp_c, vp_y + vl * K, q, live, a);
        }
        __syncthreads(); // vp_y is free: the next tile's rows load while this tile's records are
                         // written
        if (live && tb + VP_TILE < v1)
            vp_fill(vp_y, yb, vis_ray, tb + VP_TILE, min(VP_TILE, v1 - tb - VP_TILE), lane, wp,
                    nwp);
        if (vl < nv)
            vp_publish_records(r0, r1, live, rec_slot, c0cp, a, q, aero);
    }
    if (live && v0 >= v1)
        vp_copy_wait(); // no tile: the C-plane copies still complete before exit
}
#endif
#endif
#endif // !LUT_ONLY
