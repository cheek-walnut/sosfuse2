// Run the standalone CUDA kernels with one host warp per block. The shared
// counter sort and key sort must both reproduce a scalar stable sort.
#include <cassert>
#include <numeric>
#include "cuda_warp.h"

Dim blockIdx{}, threadIdx{}, blockDim{32, 1, 1};
#define threadIdx (Dim{host_lane % blockDim.x, host_lane / blockDim.x, 0})
static WarpBarrier block_barrier;
#define __syncthreads() block_barrier.wait(blockDim.x * blockDim.y)
#define __syncthreads_or(value) warp_ballot(0xffffffffu, value)
#include "cuda_plan.h"

static void atomicMax(unsigned *p, unsigned value) {
    unsigned old = __atomic_load_n(p, __ATOMIC_RELAXED);
    while (old < value && !__atomic_compare_exchange_n(p, &old, value, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
}

using std::isfinite;
#include "source_metrics.cu"

// Pointwise kernels need no inter-thread synchronization.
template <class Work>
static void launch(int n, Work work) {
    for (int i = 0; i < n; ++i) {
        blockIdx.x = i / 32;
        host_lane = i % 32;
        work();
    }
}

static void check_plan(int points, bool skip_all) {
    constexpr int nh = 8, nc = 9, cells = nh * nc;
    constexpr int segment = 1024;  // two full prefetch windows
    const int n = 4 * points, blocks = (n + segment - 1) / segment;
    std::vector<int> corners(2 * points, -1);
    std::vector<std::pair<int, int>> expected;
    for (int p = 0; p < points; ++p) {
        if (skip_all || p % 11 == 2)
            continue;
        const int base = p % 3 ? 0 : (p % (nh - 1)) * nc + (p % (nc - 1));
        corners[2 * p] = base;
        for (int k = 0; k < 4; ++k)
            expected.emplace_back(base + (k / 2) * nc + k % 2, 4 * p + k);
    }
    std::sort(expected.begin(), expected.end());
    const int records = (int)expected.size();
    std::vector<int> counts(cells * blocks), offsets(counts.size()), slot(n, -1), cell(n, -1);
    std::vector<long long> start(cells + 1);
    int error = 0;
    for (blockIdx.x = 0; blockIdx.x < blocks; ++blockIdx.x)
        run_warp([&] { vp_count(n, corners.data(), nc, cells, segment, blocks, counts.data(), &error); });
    assert(!error && std::accumulate(counts.begin(), counts.end(), 0) == records);
    std::exclusive_scan(counts.begin(), counts.end(), offsets.begin(), 0);
    for (blockIdx.x = 0; blockIdx.x < blocks; ++blockIdx.x)
        run_warp([&] { vp_scatter(n, corners.data(), nc, cells, segment, blocks, offsets.data(), slot.data()); });
    launch(cells + 1, [&] { vp_rstart(cells, blocks, records, offsets.data(), start.data()); });
    launch(32 * cells, [&] { vp_fill_cell(cells, start.data(), cell.data()); });

    std::vector<unsigned long long> keys(n);
    std::vector<int> key_slot(n, -1), key_cell(n, -1);
    launch(n, [&] { vp_keys(n, corners.data(), nc, keys.data()); });
    std::sort(keys.begin(), keys.end());
    launch(records, [&] { vp_split(records, keys.data(), key_slot.data(), key_cell.data()); });
    assert(slot == key_slot && cell == key_cell);
    for (int i = 0; i < records; ++i)
        assert(expected[i] == std::make_pair(cell[i], slot[i]));

    // A nonzero chunk base, 3 points per ray and a shorter final ray.
    const int rays = (points + 2) / 3;
    std::vector<unsigned> edges(rays + 2, 0);
    for (int r = 0; r <= rays; ++r)
        edges[r + 1] = 7 + (r + 1) + std::min(3 * r, points);
    std::vector<int> point_ray(points, -1);
    launch(rays, [&] { vp_point_ray(rays, 1, edges.data(), 1, 7, point_ray.data()); });
    for (int p = 0; p < points; ++p)
        assert(point_ray[p] == p / 3);

    std::vector<unsigned char> flags(records);
    std::vector<int> scan(records), begin(records + 1, -1), ray(records, -1);
    launch(records, [&] { vp_flags(records, slot.data(), cell.data(), point_ray.data(), flags.data()); });
    std::inclusive_scan(flags.begin(), flags.end(), scan.begin(), std::plus<int>{}, 0);
    const int visitors = records ? scan.back() : 0;
    launch(records, [&] {
        vp_visitors(records, flags.data(), scan.data(), slot.data(), point_ray.data(), begin.data(), ray.data());
    });
    begin[visitors] = records;
    int v = 0;
    for (int i = 0; i < records; ++i) {
        const int owner = slot[i] / 12;
        if (!i || cell[i] != cell[i - 1] || owner != slot[i - 1] / 12) {
            assert(v < visitors && begin[v] == i && ray[v] == owner);
            ++v;
        }
    }
    assert(v == visitors);

    constexpr int capacity = 7;
    std::vector<long long> first(cells + 1), block_start(cells + 1);
    launch(cells + 1, [&] { vp_cells(cells, records, visitors, start.data(), scan.data(), first.data()); });
    for (int c = 0; c < cells; ++c) {
        assert(begin[first[c]] == start[c]);
        block_start[c + 1] = block_start[c] + (first[c + 1] - first[c] + capacity - 1) / capacity;
    }
    assert(first.back() == visitors);
    std::vector<int> descriptors(3 * block_start.back(), -1);
    std::vector<long long> work(block_start.back(), -1);
    launch(cells, [&] {
        vp_blocks(cells, first.data(), block_start.data(), capacity, begin.data(), descriptors.data(), work.data());
    });
    long long next = 0;
    for (int b = 0; b < block_start.back(); ++b) {
        const int c = descriptors[3 * b], lo = descriptors[3 * b + 1], hi = descriptors[3 * b + 2];
        assert(lo == next && lo < hi && hi - lo <= capacity);
        assert(cell[begin[lo]] == c && cell[begin[hi] - 1] == c);
        assert(work[b] == begin[hi] - begin[lo] + 4 * (hi - lo));
        next = hi;
    }
    assert(next == visitors);
}

static void check_metrics(int waves) {
    constexpr int rows = 4111;
    const unsigned frozen = 1u << (waves - 1);
    std::vector<float> g(rows * waves), x(rows * waves);
    for (int i = 0; i < rows * waves; ++i) {
        x[i] = (i % 123 - 77) / 16.f;
        g[i] = (i % 327 - 128) / 32.f;
    }
    g[waves - 1] = NAN;
    g.back() = INFINITY;
    std::vector<unsigned> actual(6 * waves), expected(6 * waves);
    for (int i = 0; i < rows * waves; ++i) {
        const int w = i % waves;
        unsigned *out = expected.data() + (i / waves / 4096) * 3 * waves + w;
        const float value = (frozen & (1u << w)) ? x[i] : g[i];
        out[0] += !isfinite(g[i]);
        out[waves] = std::max(out[waves], __float_as_uint(std::abs(value)));
        out[2 * waves] = std::max(out[2 * waves], __float_as_uint(std::abs(value - x[i])));
    }
    blockDim = {waves, 32 / waves, 1};
    for (blockIdx.x = 0; blockIdx.x < 2; ++blockIdx.x)
        run_warp([&] {
            if (host_lane < blockDim.x * blockDim.y)
                source_metrics(g.data(), x.data(), rows, frozen, actual.data());
        });
    assert(actual == expected);
}

int main() {
    float input[32] = {-0.f};
    int found = 0;
    blockIdx.x = 0;
    run_warp([&] { vp_source_nonzero(31, input, &found); });
    assert(!found);
    input[30] = __int_as_float(1);
    run_warp([&] { vp_source_nonzero(31, input, &found); });
    assert(found);
    check_plan(11, true);
    check_plan(1, false);
    check_plan(523, false);
    check_metrics(1);
    check_metrics(15);
}
