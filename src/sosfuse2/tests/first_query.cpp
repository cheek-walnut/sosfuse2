// One warp traces two perpendicular rays through constant air.
#include "cuda_block.h"

extern "C" { float4 shared_vectors[25000]; unsigned seen[1]; }
#define atomicOr(p, n) __atomic_fetch_or(p, n, __ATOMIC_RELAXED)

// Count only explicit full-warp barriers. The host also uses barriers to
// emulate shuffles, which do not order shared memory on the device.
static thread_local bool pending_frame;
static void query_sync(unsigned mask = 0xffffffffu) {
    __syncwarp(mask);
    if (mask == 0xffffffffu)
        pending_frame = false;
}

template <class Job> static void checked_query_ray(Job &job, int cell, int64_t ray) {
    // Fail before lane 0 can overwrite the frame, even on a lockstep host.
    if (job.lane == 0 && pending_frame) {
        std::fprintf(stderr, "FastFirst QUERY missing warp barrier before ray %lld\n", ray);
        std::_Exit(1);
    }
    job.trace_ray(cell, ray, 0);
    pending_frame = true;
}

#define __syncwarp query_sync
#include "kernel.cu"
#undef __syncwarp

int main() {
    static_assert(FW == 15 && K_PHASE == 2);
    const int64_t cells[] = {0, 2}, ground[5] = {};
    const float origin[] = {0, 0, 6372, 1, 6372}, dirs[] = {0, 0, 1, 1, 0, 0};
    const float basis[] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    const RayGeometry rays[] = {{6372, 0, 0}, {0, 0, 0}};
    const PathEdge edges[] = {{0, 1}, {1, 0}, {0, 1}, {1, 0}};
    const uint32_t offsets[] = {0, 2, 4};
    const uint16_t lower[] = {1, 1};
    const float u = .5f, weight = 1.f, heights[] = {0, 80}, angles[] = {0, 3.15f};
    const float solar[4 * NCOMP] = {}, gm[4 * 4 * FW] = {}, asca[FW] = {};
    float profile[3 * PROFILE_N] = {}, ext[NCOMP * FW] = {};
    for (int i = 0; i < PROFILE_N; ++i)
        profile[3 * i] = 1.f;
    for (int w = 0; w < FW; ++w)
        ext[w] = .01f * (w + 1);
    alignas(16) float output[2 * FW * 4] = {};
    blocks(32, 1, 1, [&] {
        FastFirst job{};
        job.cells = job.nq = 1;
        job.nh = job.nc = job.nsh = job.nsx = 2;
        job.cell_off = cells;
        job.starts = origin;
        job.targets = basis;
        job.dirs = dirs;
        job.ray_geometry = rays;
        job.edge_off = offsets;
        job.edges = edges;
        job.lower = lower;
        job.gu = &u;
        job.gw = &weight;
        job.h = job.sun_h = heights;
        job.chi = angles;
        job.sun_col = solar;
        job.profile_table = profile;
        job.profile_mask = 3;
        job.height = job.air_surface = 1.f;
        job.ext = ext;
        job.asca = asca;
        job.gm = gm;
        job.goff = ground;
        job.query = output;
        job.run();
    });
    // The single node is at u^2 = 1/4. Only transverse components receive light.
    for (int ray = 0; ray < 2; ++ray)
        for (int w = 0; w < FW; ++w) {
            const double light = ext[w] * std::exp(-.25 * ext[w]) / (8 * 3.141592653589793);
            for (int k = 0; k < 4; ++k) {
                const double want = k == 1 || k == 2 * ray ? light : 0.;
                const float got = output[(ray * FW + w) * 4 + k];
                if (!(std::fabs(got - want) <= 1.e-5 * want)) {
                    std::fprintf(stderr, "ray=%d wave=%d component=%d got=%g want=%g\n", ray, w, k, got, want);
                    return 1;
                }
            }
        }
}
