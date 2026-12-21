// Read the per-node factors and four sets of contracted angular modes.
// Reduce contributions in path order and carry the compensated sum across windows.

constexpr int K = (L + 1) * (L + 2) / 2, STRIDE = 10 + (STRATO ? 2 * K : K), RECORD = 28 + L + W;
int x = thread_position_in_grid.x, q = thread_position_in_grid.y, r = thread_position_in_grid.z;
int lane = x % WN, iw = x, w = min(iw, W - 1);
float3 dl = load3(rays + 16 * r + 3);
float4 pu(1.f - dl * dl, -dl.x * dl.z), total(0.f), correction(0.f);
if (CONT) {
    auto v = prior + (r * W + w) * 8;
    total = load4(v);
    correction = load4(v + 4);
}
int s0 = offsets[r], nodes = (offsets[r + 1] - s0) * NQ;
int begin = window[0], end = min(window[1], nodes);
int previous = -1;
float4 rm0, rm1, rm2, rm3, hr, ha, hs, hs_cell, isotropic;
threadgroup float4 contributions[PN * WN];
for (int chunk = begin; chunk < end; chunk += PN) {
    int node = min(chunk + q, end - 1);
    auto pt = factors + size_t(s0 * NQ + node - begin) * RECORD;
    float att = pt[27 + L + 1 + w];
    int raw_cell = as_type<int>(pt[20]);
    bool out_low = EXTENDED && ((raw_cell & 0x40000000) != 0);
    int cell = EXTENDED ? (raw_cell & 0x1FFFFFFF) : raw_cell;
    float mix = pt[25], iso = pt[26];
    auto src = field + size_t(cell) * STRIDE * W + w;
    if (cell != previous) {
        rm0 = corners<NC, W, STRIDE>(src);
        rm1 = corners<NC, W, STRIDE>(src + W);
        rm2 = corners<NC, W, STRIDE>(src + 2 * W);
        rm3 = corners<NC, W, STRIDE>(src + 3 * W);
        if (STRATO_SEP) {
            int ir = cell / NC;
            hs_cell = float4(st_comb[3 * ir + 2], st_comb[3 * ir + 2], st_comb[3 * (ir + 1) + 2],
                             st_comb[3 * (ir + 1) + 2]);
        }
        isotropic = ftz(iso * ftz(ftz(rm0 + rm1) + rm2));
        previous = cell;
    }
    hr = float4(pt[21], pt[21], pt[22], pt[22]);
    ha = float4(pt[23], pt[23], pt[24], pt[24]);
    if (STRATO_SEP)
        hs = out_low ? float4(0.f) : hs_cell;
    float4 aer(0.f);
    float4 saer(0.f);
    if (!out_low) {
        auto map = slots + 4 * (s0 * NQ + node - begin);
        constexpr int SW = (L + 1) * W;
        auto a0 = modes + size_t(map[0]) * SW + w, a1 = modes + size_t(map[1]) * SW + w;
        auto a2 = modes + size_t(map[2]) * SW + w, a3 = modes + size_t(map[3]) * SW + w;
        float4 acc(0.f);
#pragma unroll
        for (int m = 0; m <= L; ++m) {
            int k = m * W;
            float4 v(a0[k], a1[k], a2[k], a3[k]);
            acc = ftz(acc + ftz(pt[27 + m] * v));
        }
        aer = ftz(acc * ha);
        if (STRATO_SEP) {
            auto sa0 = smodes + size_t(map[0]) * SW + w, sa1 = smodes + size_t(map[1]) * SW + w;
            auto sa2 = smodes + size_t(map[2]) * SW + w, sa3 = smodes + size_t(map[3]) * SW + w;
            float4 sacc(0.f);
#pragma unroll
            for (int m = 0; m <= L; ++m) {
                int k = m * W;
                float4 v(sa0[k], sa1[k], sa2[k], sa3[k]);
                sacc = ftz(sacc + ftz(pt[27 + m] * v));
            }
            saer = ftz(sacc * hs);
        }
    }
    float4 val, weights = load4(pt + 16);
    float4 trace(0.f);
    for (int k = 0; k < 4; ++k) {
        float4 a = load4(pt + 4 * k);
        float4 rr = ftz(ftz(a.x * rm0) + ftz(a.y * rm1));
        rr = ftz(rr + ftz(a.z * rm2));
        rr = ftz(rr + ftz(a.w * rm3));
        float4 t = ftz(hr * ftz(ftz(mix * rr) + ftz(isotropic * pu[k])));
        t = ftz(t + ftz(ftz(aer * pu[k]) * 0.5f));
        if (STRATO_SEP)
            t = ftz(t + ftz(ftz(saer * pu[k]) * 0.5f));
        val[k] = sum4(ftz(weights * t));
        if (k < 3)
            trace = ftz(trace + t);
    }
    bool4 good = trace >= 0x1p-126f;
    float4 tr = select(float4(1.f), trace, good), wt = select(float4(0.f), weights, good);
    float sumw = sum4(wt), am = sum4(ftz(wt * tr));
    if (sumw > 0.f && am >= 0x1p-126f) {
        float logs = sum4(wt * fast::log(tr));
        val = ftz(val * fast::exp(logs - sumw * fast::log(am / sumw)));
    }
    contributions[q * WN + lane] = ftz(val * att);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!q) {
        float4 block(0.f);
        for (int i = 0; i < min(PN, end - chunk); ++i)
            block = ftz(block + contributions[i * WN + lane]);
        accumulate(block, total, correction);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
if (!q && iw < W) {
    auto v = out + (r * W + w) * (SAVE ? 8 : 4);
    store4(v, total);
    if (SAVE)
        store4(v + 4, correction);
}
