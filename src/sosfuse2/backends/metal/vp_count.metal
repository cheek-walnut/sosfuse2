// Count live corner records per active source cell in each sample block.

threadgroup atomic_int hist[NLCELL];
uint lid = thread_position_in_threadgroup.x;
uint b = threadgroup_position_in_grid.x;
for (int c = int(lid); c < NLCELL; c += 256)
    atomic_store_explicit(&hist[c], 0, memory_order_relaxed);
threadgroup_barrier(mem_flags::mem_threadgroup);
int ns = meta[0], seg_n = meta[1];
int n0 = int(b) * seg_n;
int n1 = min(ns, n0 + seg_n);
for (int n = n0 + int(lid); n < n1; n += 256) {
    if (seg_depth[n / NQ] >= 92.f)
        continue;
    int raw = c0cp[2 * n];
    if (EXTENDED && (raw & 0x40000000))
        continue;
    int c0 = EXTENDED ? (raw & 0x1FFFFFFF) : raw;
    int ir = c0 / NC, jc = c0 - ir * NC;
    int li0 = live_map[ir];
    if (li0 >= 0) {
        int lc = li0 * NC + jc;
        atomic_fetch_add_explicit(&hist[lc], 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&hist[lc + 1], 1, memory_order_relaxed);
    }
    int li1 = live_map[ir + 1];
    if (li1 >= 0) {
        int lc = li1 * NC + jc;
        atomic_fetch_add_explicit(&hist[lc], 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&hist[lc + 1], 1, memory_order_relaxed);
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (int c = int(lid); c < NLCELL; c += 256)
    counts[c * NB + int(b)] = atomic_load_explicit(&hist[c], memory_order_relaxed);
