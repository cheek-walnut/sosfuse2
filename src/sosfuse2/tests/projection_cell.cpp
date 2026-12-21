// Run complete one-warp cells, empty and occupied, with a known boundary source.
// Only lane zero claims queue slots. Blocks finish in reverse order to exercise
// both halves of the split reduction without simulating a device memory model.
#include "cuda_warp.h"

Dim blockIdx{}, threadIdx{}, blockDim{32, 1, 1};
extern "C" { float4 shared_vectors[(HOST_BYTES + 15) / 16]; }
static int add_ticket(int *p, int n) {
    const int previous = *p;
    *p += n;
    return previous;
}

#define threadIdx (Dim{host_lane, 0, 0})
#define __syncthreads() warp_sync()
#define __syncthreads_or(p) (warp_ballot(0xffffffffu, (p)) != 0)
#define atomicAdd(p, n) add_ticket((p), (n))
#include "kernel.cu"

int main(int argc, char **argv) {
    if (argc != 2)
        return 1;
    const int cells = std::atoi(argv[1]);
    const auto offsets = read_vector<int64_t>(cells + 1);
    const int nr = offsets.back();
    const auto targets = read_vector<float>(9 * cells);
    const auto dirs = read_vector<float>(3 * nr);
    const auto weights = read_vector<float>(nr);
    const auto aa = read_vector<float>(K), bb = read_vector<float>(K), dd = read_vector<float>(33);
    const auto light = read_vector<float>(FW * (nr + 1));
    if (std::getchar() != EOF)
        return 2;

    // Stored zero-length pieces have different counts to force a real permutation.
    std::vector<uint32_t> edge_off(nr + 1);
    std::vector<int32_t> end_j(nr);
    std::vector<uint8_t> hits(nr);
    for (int i = 0; i < nr; ++i) {
        edge_off[i + 1] = edge_off[i] + 1 + i % 5;
        end_j[i] = i;
        hits[i] = i % 7 != 0;
    }
    std::vector<PathEdge> edges(edge_off.back());
    std::vector<RayGeometry> geometry(nr);
    std::vector<uint16_t> lower(nr);
    std::vector<float> starts(5 * cells), end_f(nr, .25f), end_col(NCOMP * nr);
    float ext[NCOMP * FW] = {}, sun_h[2] = {}, density[] = {1.f, .5f};
    const int parts = TransportPolicy::split_cells ? SPLIT_S : 1;
    std::vector<int> order(cells * parts), split_count(cells), tickets(cells + 1);
    for (int i = 0; i < cells * parts; ++i)
        order[i] = cells * parts - i - 1;
    std::vector<float> rays(4 * TW * (nr - offsets.front()), NAN);
    std::vector<float> moments(cells * NMOM * TW, NAN), errors(moments.size(), NAN), flux(cells * TW, NAN);
    std::vector<float> scratch(2 * (parts - 1) * moments.size(), NAN);
    std::vector<ProjectionSum> partial(parts * cells * TW, {NAN, NAN});

    Transport<Sample> input{};
    input.cells = cells;
    input.nh = 2;
    input.cell_off = offsets.data();
    input.cell_order = order.data();
    input.starts = starts.data();
    input.targets = targets.data();
    input.dirs = dirs.data();
    input.weights = weights.data();
    input.aa = aa.data();
    input.bb = bb.data();
    input.dd = dd.data();
    input.edge_off = edge_off.data();
    input.edges = edges.data();
    input.ray_geometry = geometry.data();
    input.lower = lower.data();
    input.hr = input.ha = input.st_density = density;
    input.ext = input.st_ext = ext;
    input.sun_h = sun_h;
    input.end_j = end_j.data();
    input.end_f = end_f.data();
    input.end_col = input.st_end_col = end_col.data();
    input.hits = hits.data();
    input.boundary = light.data();
    input.albedo = .2f;
    input.ray_sync = tickets.data();
    input.ray_rads = rays.data();
    input.moments = moments.data();
    input.moment_error = errors.data();
    input.flux = flux.data();
    input.split_count = split_count.data();
    input.split_scratch = scratch.data();
    input.split_flux = partial.data();
    run_warp([&] {
        for (int block = 0; block < cells * parts; ++block) {
            if (host_lane == 0)
                blockIdx.x = block;
            warp_sync();
            auto lane = input;
            lane.run();
            warp_sync();
        }
    });
    if constexpr (TransportPolicy::split_cells)
        for (int count : split_count)
            if (count != parts)
                return 3;
    if constexpr (TransportPolicy::split_rays)
        for (int i = 0; i < cells; ++i)
            if (tickets[i + 1] != offsets[i + 1] - offsets[i])
                return 4;

    if (K_PHASE == 0)
        std::fwrite(moments.data(), sizeof(float), moments.size(), stdout);
    std::fwrite(flux.data(), sizeof(float), flux.size(), stdout);
}
