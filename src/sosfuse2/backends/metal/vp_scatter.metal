// Scatter live corner records (ray, cp_bits) grouped by active source cell in monotonic order.

threadgroup int run[NLCELL];
uint lid = thread_position_in_threadgroup.x;
uint b = threadgroup_position_in_grid.x;
for (int c = int(lid); c < NLCELL; c += 32)
    run[c] = offs[c * NB + int(b)];
simdgroup_barrier(mem_flags::mem_threadgroup);
int ns = meta[0], seg_n = meta[1];
int n0 = int(b) * seg_n;
int n1 = min(ns, n0 + seg_n);
auto out_rcp = (device uint2 *)sorted_rcp;
auto inv4 = (device int4 *)inv_slot;
for (int n_base = n0; n_base < n1; n_base += 32) {
    int n = n_base + int(lid);
    bool in_range = n < n1;
    int seg = in_range ? (n / NQ) : 0;
    bool live_seg = in_range && (seg_depth[seg] < 92.f);
    int raw = live_seg ? c0cp[2 * n] : -1;
    bool active_node = live_seg && (!EXTENDED || !(raw & 0x40000000));
    int c0 = active_node ? (EXTENDED ? (raw & 0x1FFFFFFF) : raw) : -1;
    uint cp_bits = active_node ? uint(c0cp[2 * n + 1]) : 0u;
    uint r_id = active_node ? uint(owners[seg]) : 0u;
    int ir = active_node ? (c0 / NC) : 0;
    int jc = active_node ? (c0 - ir * NC) : 0;
    int li0 = active_node ? live_map[ir] : -1;
    int li1 = active_node ? live_map[ir + 1] : -1;
    bool any_live = (li0 >= 0) || (li1 >= 0);
    uint2 rcp = uint2(r_id, cp_bits);
    int4 iv = int4(-1);
    uint active = uint(simd_vote::vote_t(simd_ballot(any_live)));
    while (active) {
        int leader = ctz(active);
        int tc = simd_shuffle(c0, ushort(leader));
        bool match = any_live && (c0 == tc);
        uint m_mask = uint(simd_vote::vote_t(simd_ballot(match)));
        int rank = popcount(m_mask & ((1u << lid) - 1u));
        int cnt = popcount(m_mask);
        int t_li0 = simd_shuffle(li0, ushort(leader));
        int t_li1 = simd_shuffle(li1, ushort(leader));
        int t_jc = simd_shuffle(jc, ushort(leader));
        if (t_li0 >= 0) {
            int lc = t_li0 * NC + t_jc;
            int p0 = run[lc];
            int p1 = run[lc + 1];
            if (match) {
                out_rcp[p0 + rank] = rcp;
                out_rcp[p1 + rank] = rcp;
                iv.x = p0 + rank;
                iv.y = p1 + rank;
            }
            if (int(lid) == leader) {
                run[lc] = p0 + cnt;
                run[lc + 1] = p1 + cnt;
            }
        }
        if (t_li1 >= 0) {
            int lc = t_li1 * NC + t_jc;
            int p2 = run[lc];
            int p3 = run[lc + 1];
            if (match) {
                out_rcp[p2 + rank] = rcp;
                out_rcp[p3 + rank] = rcp;
                iv.z = p2 + rank;
                iv.w = p3 + rank;
            }
            if (int(lid) == leader) {
                run[lc] = p2 + cnt;
                run[lc + 1] = p3 + cnt;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        active &= ~m_mask;
    }
    if (any_live)
        inv4[n] = iv;
}
