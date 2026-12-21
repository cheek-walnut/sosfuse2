// Contract four wavelengths per vector in windows of 64 records. The plane is
// packed by order then degree and includes sqrt(2) for nonzero orders.

constexpr int K = (L + 1) * (L + 2) / 2;
constexpr int NSG = NTG / 32;
threadgroup float4 plane4[K * 4];

uint lid = thread_position_in_threadgroup.x;
uint tgid = threadgroup_position_in_grid.x;
if (int(tgid) >= bstart[NLCELL])
    return;

int c = blk[3 * int(tgid)];
int s0 = blk[3 * int(tgid) + 1];
int s1 = blk[3 * int(tgid) + 2];
if (s0 >= s1)
    return;

auto cell_sh4 = (device const float4 *)(src_sh + size_t(c) * K * 16);
for (int i = int(lid); i < K * 4; i += NTG)
    plane4[i] = cell_sh4[i];
threadgroup_barrier(mem_flags::mem_threadgroup);

float ha_c = densities[2 * (c / NC) + 1];
int sg = int(lid >> 5);
int lane = int(thread_index_in_simdgroup);
int v = lane >> 2;
int q = lane & 3;
int total = s1 - s0;
int p0 = s0 + (total * sg) / NSG;
int p1 = s0 + (total * (sg + 1)) / NSG;

auto in_rcp = (device const uint2 *)sorted_rcp;
auto out_a4 = (device float4 *)aero;
int cur = p0;
while (cur < p1) {
    int win = min(64, p1 - cur);
    int i0 = cur + lane;
    int i1 = cur + 32 + lane;
    int r0 = i0 < p1 ? int(in_rcp[i0].x) : -1;
    int r1 = i1 < p1 ? int(in_rcp[i1].x) : -1;
    int prev0 = simd_shuffle_up(r0, 1);
    int last0 = simd_shuffle(r0, ushort(31));
    int prev1_up = simd_shuffle_up(r1, 1);
    int prev1 = lane == 0 ? last0 : prev1_up;
    bool new0 = (i0 < p1) && (lane == 0 || r0 != prev0);
    bool new1 = (i1 < p1) && (r1 != prev1);
    uint mask0 = uint(simd_vote::vote_t(simd_ballot(new0)));
    uint mask1 = uint(simd_vote::vote_t(simd_ballot(new1)));
    ulong mask64 = ulong(mask0) | (ulong(mask1) << 32);
    int n_vis = popcount(mask0) + popcount(mask1);

    int my_start = win, my_end = win;
    ulong m_scan = mask64;
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (m_scan) {
            int pos = int(ctz(m_scan));
            m_scan &= m_scan - 1ull;
            int next_pos = m_scan ? int(ctz(m_scan)) : win;
            if (v == t) {
                my_start = pos;
                my_end = next_pos;
            }
        }
    }
    int advance = (n_vis > 8) ? int(ctz(m_scan)) : win;
    bool has_v = (v < min(n_vis, 8));
    int r_lo = simd_shuffle(r0, ushort(my_start & 31));
    int r_hi = simd_shuffle(r1, ushort(my_start & 31));
    int cand_r = my_start < 32 ? r_lo : r_hi;

    if (has_v) {
        float mu = compact[9 * cand_r + 2];
        float st = compact[9 * cand_r + 6];
        float4 modes[L + 1];
        float diag = 0.28209479177387814f;
        int idx = 0;
#pragma unroll
        for (int m = 0; m <= L; ++m) {
            if (m > 0)
                diag = (diag * NORMS_ML[idx].x) * st;
            float z0 = diag;
            float4 acc = z0 * plane4[idx * 4 + q];
            ++idx;
            if (m < L) {
                float4 p1_tg = plane4[idx * 4 + q];
                float z1 = (NORMS_ML[idx].x * mu) * z0;
                acc = fma(float4(z1), p1_tg, acc);
                ++idx;
                for (int l = m + 2; l <= L; ++l) {
                    float4 p_tg = plane4[idx * 4 + q];
                    float2 nm = NORMS_ML[idx];
                    float z2 = (nm.x * mu) * z1 - nm.y * z0;
                    acc = fma(float4(z2), p_tg, acc);
                    z0 = z1;
                    z1 = z2;
                    ++idx;
                }
            }
            modes[m] = acc;
        }
        int off = my_start;
        for (; off + 1 < my_end; off += 2) {
            uint g0 = uint(cur + off);
            uint g1 = g0 + 1u;
            float cp0 = as_type<float>(in_rcp[g0].y);
            float cp1 = as_type<float>(in_rcp[g1].y);
            float cp2_0 = 2.f * cp0;
            float cp2_1 = 2.f * cp1;
            float4 val0 = modes[0];
            float4 val1 = modes[0];
            float prev0 = 1.f, cm0 = cp0;
            float prev1 = 1.f, cm1 = cp1;
#pragma unroll
            for (int m = 1; m <= L; ++m) {
                float4 mm = modes[m];
                val0 = fma(float4(cm0), mm, val0);
                val1 = fma(float4(cm1), mm, val1);
                float next0 = cp2_0 * cm0 - prev0;
                float next1 = cp2_1 * cm1 - prev1;
                prev0 = cm0;
                cm0 = next0;
                prev1 = cm1;
                cm1 = next1;
            }
            out_a4[g0 * 4u + uint(q)] = ftz(val0 * ha_c);
            out_a4[g1 * 4u + uint(q)] = ftz(val1 * ha_c);
        }
        if (off < my_end) {
            uint gidx = uint(cur + off);
            float cp = as_type<float>(in_rcp[gidx].y);
            float cp2 = 2.f * cp;
            float4 val = modes[0];
            float prev = 1.f, cm = cp;
#pragma unroll
            for (int m = 1; m <= L; ++m) {
                val = fma(float4(cm), modes[m], val);
                float next = cp2 * cm - prev;
                prev = cm;
                cm = next;
            }
            out_a4[gidx * 4u + uint(q)] = ftz(val * ha_c);
        }
    }
    cur += advance;
}
