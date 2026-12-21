// Only lane zero's own vote is needed to select one node on this radial grid.
#include "cuda_scalar.h"
extern "C" {
float2 staged_plane[1];
}
#define __ballot_sync(mask, predicate) ((predicate) ? 1u : 0u)
#include "kernel.cu"

extern "C" void direct_cells(const float *p, const float *chi, int nc, int *result) {
    blockDim.x = 128;
    const float d[3] = {0.f, 1.f, 0.f};
    const float h[] = {0.f, 80.f}, density[] = {1.f, 1.f}, u = 0.f;
    const int64_t cells[] = {0, 1};
    const uint32_t offsets[] = {0, 2};
    const uint16_t lower = 1;
    const RayGeometry ray{p[1], 0.f, 0.f};
    const PathEdge edges[] = {{0.f, 1.f}, {1.f, 0.f}};
    int2 record{};
    vp_c0cp_chunk(1, 2, nc, 1, 0, 1, 0, cells, p, d, offsets, edges, &lower, &ray, &u, h, chi, density,
                  density, &record, density);
    SlimPoint sample{};
    point_slim(sample, p, d, SlimFrame{}, path_segment(p, ray, edges, true), u, 1.f, h, 2, chi, nc);
    result[0] = record.x;
    result[1] = sample.cell[0];
}
