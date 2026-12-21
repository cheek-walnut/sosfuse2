// Partition visitors into blocks. One threadgroup writes the offsets and block map.

threadgroup int sg_sum[8];
threadgroup int tg_tot;
uint lid = thread_position_in_threadgroup.x;
int sg = int(lid >> 5), lane = int(thread_index_in_simdgroup);
int total_recs = inc[NLCELL * NB - 1];
int blk_carry = 0;
for (int base = 0; base < NLCELL; base += 256) {
    int lc = base + int(lid);
    int s0 = lc < NLCELL ? offs[lc * NB] : total_recs;
    int s1 = (lc + 1 < NLCELL) ? offs[(lc + 1) * NB] : total_recs;
    int nblk = lc < NLCELL ? (s1 - s0 + (BLK - 1)) / BLK : 0;
    int excl = simd_prefix_exclusive_sum(nblk);
    if (lane == 31)
        sg_sum[sg] = excl + nblk;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        int sv = lane < 8 ? sg_sum[lane] : 0;
        int sp = simd_prefix_exclusive_sum(sv);
        if (lane < 8)
            sg_sum[lane] = sp;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int b0 = blk_carry + sg_sum[sg] + excl;
    if (sg == 7 && lane == 31)
        tg_tot = sg_sum[7] + excl + nblk;
    if (lc < NLCELL) {
        bstart[lc] = b0;
        int li = lc / NC, jc = lc - li * NC;
        int c = live_ir[li] * NC + jc;
        for (int t = 0; t < nblk; ++t) {
            int a = s0 + t * BLK;
            int e = min(s1, a + BLK);
            blk[3 * (b0 + t)] = c;
            blk[3 * (b0 + t) + 1] = a;
            blk[3 * (b0 + t) + 2] = e;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    blk_carry += tg_tot;
}
if (lid == 0)
    bstart[NLCELL] = blk_carry;
