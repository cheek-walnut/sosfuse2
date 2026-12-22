// Check the actual pointers returned by bind_shared against the host launch
// budget. Each byte has at most one owner. Wide arrays must start aligned.
#include <cstdlib>
#include "cuda_warp.h"
Dim blockIdx{}, threadIdx{}, blockDim{};
extern "C" { float4 shared_vectors[25000]; }
#include "kernel.cu"

namespace {
alignas(16) unsigned char block[HOST_BYTES];
bool claimed[HOST_BYTES];
int high = 0;

template <class T>
void claim(T *data, int count, const char *name) {
    const auto address = reinterpret_cast<unsigned long long>(data);
    const auto base = reinterpret_cast<unsigned long long>(block);
    if (address < base || address + count * sizeof(T) > base + HOST_BYTES || address % alignof(T)) {
        std::fprintf(stderr, "%s at %lld, %zu bytes, alignment %zu, budget %d\n",
                     name, (long long)(address - base), count * sizeof(T), alignof(T), HOST_BYTES);
        std::abort();
    }
    const int start = int(address - base);
    const int end = start + count * sizeof(T);
    for (int i = start; i < end; ++i) {
        if (claimed[i]) {
            std::fprintf(stderr, "overlap in %s at byte %d\n", name, i);
            std::abort();
        }
        claimed[i] = true;
    }
    high = max(high, end);
}
}

int main() {
    using Policy = TransportPolicy;
    float outputs[2 * NMOM * TW]{};
    for (int warp = 0; warp < HOST_WARPS; ++warp) {
#ifdef FAST_FIRST
        {
            FastFirst t{};
            t.nwarps = HOST_WARPS;
            t.warp = warp;
            auto *ground = t.bind_shared(reinterpret_cast<float *>(block));
            if (warp == 0)
                claim(ground, TW, "ground");
            claim(t.frame, 1, "ray frame");
            claim(t.fpts, FAST_BATCH, "first-light points");
            claim(t.first_panels, FAST_BATCH + 1, "midpoints");
            claim(t.fB, 12, "target frame");
            claim(t.ground_phase, Policy::strato ? 168 : 32, "ground scratch");
            continue;
        }
#endif
        Transport<Sample> t{};
        t.nwarps = HOST_WARPS;
        t.warp = warp;
        t.moments = outputs;
        t.moment_error = outputs + NMOM * TW;
        const auto memory = t.bind_shared(0, 0, reinterpret_cast<float *>(block));
        if (warp == 0) {
            if constexpr (Policy::global_accum) {
                if (memory.acc != t.moments || memory.error != t.moment_error)
                    return 1;
            } else {
                claim(memory.acc, memory.nm, "moments");
                claim(memory.error, memory.nm, "corrections");
            }
            claim(memory.ground, TW, "ground");
            claim(memory.Y, HOST_WARPS * YPAD, "SH workspace");
            claim(memory.rads, HOST_WARPS * 4 * TW, "radiance");
            claim(memory.cosdest, HOST_WARPS * 33, "cosines");
            if constexpr (Policy::compact_warm) {
                claim(t.cell_B, 12, "cell frame");
            } else {
                claim(memory.err, HOST_WARPS * 4 * TW, "radiance correction");
                claim(t.samples, HOST_WARPS, "samples");
            }
            if constexpr (Policy::sort_rays) {
                claim(t.order->key, 256, "keys");
                claim(t.order->permutation, 256, "permutation");
            }
        }
        claim(t.frame, 1, "ray frame");
        if constexpr (Policy::compact_warm) {
            claim(t.warm_cm, 33, "warm cosines");
            if constexpr (SH_L == 32)
                claim(t.warm_c32, 4 * TW, "order 32");
        } else {
            const bool fused = Policy::ground_fused && !Policy::split_rays && K_PHASE != 2;
            claim(t.ground_phase, fused ? 162 : 32, "ground scratch");
        }
#ifdef AEROSOL_POL
        claim(t.pol, 1, "polarization");
#endif
        if constexpr (Policy::batched_points)
            claim(t.pts, Policy::batch_size, "points");
    }
    // The host leaves at most one vector of slack for point alignment.
    if (HOST_BYTES - high > 16) {
        std::fprintf(stderr, "used %d of %d bytes\n", high, HOST_BYTES);
        return 2;
    }
}
