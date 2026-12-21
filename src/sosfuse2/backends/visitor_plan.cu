// Visitor plans for the split aerosol producer. Compiled separately by solve/ksplit_plan.py.
//
// Each point has four source-cell corners. Its (point, corner) record number is
// also the output slot for sos_vprod. Sort slots by cell, keeping slot order
// within a cell. A visitor is one run of (cell, ray) in that sorted sequence.
// All offsets are local to the chunk unless the argument is a bundle offset.

// Test a bounded contiguous span. Treat both signs of zero as zero, and
// every other FP32 bit pattern (including subnormals and NaNs) as nonzero.
extern "C" __global__ void vp_source_nonzero(int n, const float *source, int *found) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const bool live = i < n && (__float_as_uint(source[i]) & 0x7fffffffu);
    if (__syncthreads_or(live) && threadIdx.x == 0)
        atomicOr(found, 1);
}

// c0cp contains two int32 words per point. A negative base cell denotes a
// skipped segment. All four slots of that point are absent from the plan.
__device__ __forceinline__ int corner_cell(int base, int corner, int stride) {
    if (base < 0)
        return -1;
    const int offset = corner == 0 ? 0 : corner == 1 ? 1 : corner == 2 ? stride : stride + 1;
    return base + offset;
}

__device__ __forceinline__ int record_cell(long long slot, const int *c0cp, int nc) {
    return corner_cell(c0cp[2 * (slot >> 2)], int(slot & 3), nc);
}

// For grids larger than the shared counter array, sort 64-bit (cell, slot)
// keys. Invalid keys sort to the end. The host splits only the valid prefix.
extern "C" __global__ void vp_keys(long long n, const int *c0cp, int nc, unsigned long long *keys) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const unsigned long long cell = (unsigned)record_cell(i, c0cp, nc);
    keys[i] = (cell << 32) | (unsigned long long)i;
}

extern "C" __global__ void vp_split(long long n, const unsigned long long *keys, int *slot, int *cell) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const unsigned long long key = keys[i];
    slot[i] = (int)(key & 0xffffffffull);
    cell[i] = (int)(key >> 32);
}

// Stable counting sort. Each block owns one contiguous segment of slots.
// An exclusive scan of counts[cell][block] gives each block a disjoint
// destination range per cell. The host checks the error flag before scatter.
extern "C" __global__ void vp_count(long long n, const int *c0cp, int nc, int ncell, int segment,
                                    int blocks, int *counts, int *error) {
    extern __shared__ int cnt[];
    for (int c = threadIdx.x; c < ncell; c += blockDim.x)
        cnt[c] = 0;
    __syncthreads();

    const long long start = (long long)blockIdx.x * segment;
    const long long end = min(n, start + segment);
    for (long long i = start + threadIdx.x; i < end; i += blockDim.x) {
        const int c = record_cell(i, c0cp, nc);
        if (c >= ncell)
            atomicOr(error, 1);
        else if (c >= 0)
            atomicAdd(&cnt[c], 1);
    }
    __syncthreads();
    for (int c = threadIdx.x; c < ncell; c += blockDim.x)
        counts[(long long)c * blocks + blockIdx.x] = cnt[c];
}

// One warp per block. A tile covers 8 points × 4 corners in slot order.
// Even invalid lanes take part in every warp intrinsic and barrier.
__device__ __forceinline__ void scatter_tile(int base, int nc, long long i, long long end, int lane,
                                              int *run, int *slot) {
    const int cell = i < end ? corner_cell(base, lane & 3, nc) : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, cell);
    const int rank = __popc(peers & ((1u << lane) - 1u));
    const int position = cell >= 0 ? run[cell] + rank : -1;
    // All peers read the same cursor before the last peer advances it.
    __syncwarp();
    if (cell >= 0 && rank == __popc(peers) - 1)
        run[cell] += rank + 1;
    __syncwarp();
    if (position >= 0)
        slot[position] = (int)i;
}

extern "C" __global__ void vp_scatter(long long n, const int *c0cp, int nc, int ncell, int segment,
                                      int blocks, const int *offsets, int *slot) {
    extern __shared__ int run[];
    const int lane = threadIdx.x;
    for (int c = lane; c < ncell; c += 32)
        run[c] = offsets[(long long)c * blocks + blockIdx.x];
    __syncwarp();

    // Segment starts are multiples of 128 slots. Read one point per lane
    // and broadcast the eight bases needed by each of four consecutive tiles.
    const long long start = (long long)blockIdx.x * segment;
    const long long end = min(n, start + segment);
    const long long first_point = start >> 2;
    const long long last_point = (end + 3) >> 2;
    constexpr int prefetch = 4;
    int next[prefetch];
#pragma unroll
    for (int j = 0; j < prefetch; ++j) {
        const long long p = first_point + 32 * j + lane;
        next[j] = p < last_point ? c0cp[2 * p] : -1;
    }
    for (long long p = first_point; p < last_point; p += 32 * prefetch) {
        int current[prefetch];
#pragma unroll
        for (int j = 0; j < prefetch; ++j) {
            current[j] = next[j];
            const long long q = p + 32 * (prefetch + j) + lane;
            next[j] = q < last_point ? c0cp[2 * q] : -1;
        }
#pragma unroll
        for (int j = 0; j < prefetch; ++j) {
            if (p + 32 * j >= last_point)
                break;
#pragma unroll
            for (int tile = 0; tile < 4; ++tile) {
                const long long i = 4 * (p + 32 * j) + 32 * tile + lane;
                const int base = __shfl_sync(0xffffffffu, current[j], 8 * tile + (lane >> 2));
                scatter_tile(base, nc, i, end, lane, run, slot);
            }
        }
    }
}

// Expand cell runs with coalesced writes. The first block's offset is the
// start of the cell in sorted order. The terminal offset is the record count.
extern "C" __global__ void vp_rstart(int ncell, int blocks, long long nrec, const int *offsets,
                                      long long *record_start) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c <= ncell)
        record_start[c] = c < ncell ? (long long)offsets[(long long)c * blocks] : nrec;
}

extern "C" __global__ void vp_fill_cell(int ncell, const long long *record_start, int *cell) {
    const int c = blockIdx.x;
    const long long begin = record_start[c], end = record_start[c + 1];
    for (long long i = begin + threadIdx.x; i < end; i += blockDim.x)
        cell[i] = c;
}

// edge_off is bundle-relative. Each ray has one more edge than segment.
extern "C" __global__ void vp_point_ray(int nray, long long ray_start, const unsigned int *edge_off,
                                        int nq, long long base, int *point_ray) {
    const int local = blockIdx.x * blockDim.x + threadIdx.x;
    if (local >= nray)
        return;
    const long long r = ray_start + local;
    const long long begin = ((long long)edge_off[r] - r) * nq - base;
    const long long end = ((long long)edge_off[r + 1] - (r + 1)) * nq - base;
    for (long long p = begin; p < end; ++p)
        point_ray[p] = local;
}

// Mark each new visitor. The host computes the inclusive sum of these flags,
// so scan[i] - 1 is the zero-based visitor index at record i.
extern "C" __global__ void vp_flags(long long n, const int *slot, const int *cell,
                                    const int *point_ray, unsigned char *flag) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    flag[i] = i == 0 || cell[i] != cell[i - 1] || point_ray[slot[i] >> 2] != point_ray[slot[i - 1] >> 2];
}

extern "C" __global__ void vp_visitors(long long n, const unsigned char *flag, const int *scan,
                                       const int *slot, const int *point_ray, int *vis_rbeg, int *vis_ray) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || !flag[i])
        return;
    const int visitor = scan[i] - 1;
    vis_rbeg[visitor] = (int)i;
    vis_ray[visitor] = point_ray[slot[i] >> 2];
}

extern "C" __global__ void vp_cells(int ncell, long long nrec, int nvis, const long long *record_start,
                                    const int *scan, long long *visitor_start) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c > ncell)
        return;
    const long long first = record_start[c];
    visitor_start[c] = first < nrec ? (long long)(scan[first] - 1) : (long long)nvis;
}

// Each block consumed by sos_vprod owns [begin, end) visitors of one cell.
// Optional work estimates count records plus four units per visitor.
extern "C" __global__ void vp_blocks(int ncell, const long long *visitor_start, const long long *block_start,
                                     int visitors_per_block, const int *vis_rbeg, int *blocks, long long *work) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ncell)
        return;
    const long long first = visitor_start[c], last = visitor_start[c + 1];
    for (long long b = block_start[c]; b < block_start[c + 1]; ++b) {
        const long long begin = first + (b - block_start[c]) * visitors_per_block;
        const long long end = min(begin + visitors_per_block, last);
        blocks[3 * b] = c;
        blocks[3 * b + 1] = (int)begin;
        blocks[3 * b + 2] = (int)end;
        if (work)
            work[b] = (long long)(vis_rbeg[end] - vis_rbeg[begin]) + 4 * (end - begin);
    }
}
