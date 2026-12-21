// Each subgroup scans Simpson panels for one retained path interval.

uint tid = thread_position_in_grid.x;
int seg = tid / P, local = tid % P;
int r = 0;
if (local == 0) {
    int left = 0, right = ro_shape[0] - 1;
    while (left + 1 < right) {
        int mid = (left + right) >> 1;
        if (ro[mid] <= seg)
            left = mid;
        else
            right = mid;
    }
    r = left;
    owners[seg] = r;
}
r = simd_shuffle(r, ushort((thread_index_in_simdgroup / P) * P));
auto ray = rays + 29 * r;
float base = EXTENDED ? 0.f : intervals[2 * seg], span = intervals[2 * seg + 1], width = abs(span);
bool lower = span > 0.f;
float start = lower ? base : base + span;
float3 origin = EXTENDED ? load3(seg_ext + 11 * seg) : load3(ray);
float pd = EXTENDED ? seg_ext[11 * seg + 4] : ray[10];
float h0 = EXTENDED ? seg_ext[11 * seg + 3] : ray[11];
float shell = EXTENDED ? seg_ext[11 * seg + 7] : 0.f;
float top = phys[0];
// For long quadratures, carry the last inclusive sum to the next SIMD scan.
float4 carry(0.f);
float carry4 = 0.f;
float carry_st = 0.f;
for (int first = 0; first <= NQ; first += P) {
    int k = first + local;
    float u = k < NQ ? quad[2 * k] : 1.f;
    float old_u = k == 0 ? 0.f : k <= NQ ? quad[2 * (k - 1)] : 1.f;
    float v = lower ? u : 1.f - u;
    float f = lower ? u * u : u * (2.f - u);
    float old_f = lower ? old_u * old_u : old_u * (2.f - old_u);
    float t = fma(span, v * v, base);
    float h = (EXTENDED && k == NQ)
                  ? endpoint_support_height(seg_ext[11 * seg + 10], seg_ext[11 * seg + 9], phys)
                  : path_altitude<EXTENDED>(t, pd, h0, shell, top);
    Density now = density<MASK, LAYER, NT, EXTENDED>(h, tab, phys, aer);
    float now_st = STRATO ? strato_density<EXTENDED>(h, phys) : 0.f;
    float tm = fma(width, 0.5f * (old_f + f), start);
    float hm = path_altitude<EXTENDED>(tm, pd, h0, shell, top);
    Density mid = density<MASK, LAYER, NT, EXTENDED>(hm, tab, phys, aer);
    float mid_st = STRATO ? strato_density<EXTENDED>(hm, phys) : 0.f;
    float panel = (f - old_f) * width / 6.f;
    Density old = {simd_shuffle_up(now.p, 1), simd_shuffle_up(now.o4, 1)};
    float old_st = STRATO ? simd_shuffle_up(now_st, 1) : 0.f;
    if (local == 0) {
        float last = lower ? old_u : 1.f - old_u;
        float pt = lower || k > 0 ? fma(span, last * last, base) : start;
        float ho = (EXTENDED && k == 0)
                       ? endpoint_support_height(seg_ext[11 * seg + 8], seg_ext[11 * seg + 9], phys)
                       : path_altitude<EXTENDED>(pt, pd, h0, shell, top);
        old = density<MASK, LAYER, NT, EXTENDED>(ho, tab, phys, aer);
        if (STRATO)
            old_st = strato_density<EXTENDED>(ho, phys);
    }
    float4 acc = panel * ((old.p + now.p) + 4.f * mid.p);
    float acc4 = panel * ((old.o4 + now.o4) + 4.f * mid.o4);
    float acc_st = STRATO ? panel * ((old_st + now_st) + 4.f * mid_st) : 0.f;
    for (ushort stride = 1; stride < P; stride *= 2) {
        float4 v = simd_shuffle_up(acc, stride);
        float z = simd_shuffle_up(acc4, stride);
        float zs = STRATO ? simd_shuffle_up(acc_st, stride) : 0.f;
        if (local >= stride) {
            acc += v;
            acc4 += z;
            if (STRATO)
                acc_st += zs;
        }
    }
    acc += carry;
    acc4 += carry4;
    if (STRATO)
        acc_st += carry_st;
    if (k < NQ) {
        int n = seg * NQ + k;
        device float *pt = points + 12 * n;
        pt[0] = 2.f * (width * v) * quad[2 * k + 1];
        pt[3] = acc4;
        store4(pt + 4, acc);
        if (STRATO)
            st_acc[n] = acc_st;
        int c0_flags = 0;
        if (EXTENDED) {
            if (h > phys[10])
                c0_flags |= 0x20000000;
            if (h > phys[9])
                c0_flags |= 0x40000000;
        }
        node_frame(pt, c0cp + 2 * n, h, t, origin, ray, hg, NH, cg, NC, c0_flags);
    } else if (k == NQ) {
        constexpr int NSEG = STRATO ? 6 : 5;
        store4(segment_sum + NSEG * seg, acc);
        segment_sum[NSEG * seg + 4] = acc4;
        if (STRATO)
            segment_sum[NSEG * seg + 5] = acc_st;
    }
    if (NQ >= P) {
        ushort last = ushort((thread_index_in_simdgroup / P) * P + P - 1);
        carry = simd_shuffle(acc, last);
        carry4 = simd_shuffle(acc4, last);
        if (STRATO)
            carry_st = simd_shuffle(acc_st, last);
    }
}
