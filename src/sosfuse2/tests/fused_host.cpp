#include "cuda_launch.h"

extern "C" {
// The host defines the dynamic shared arrays for the translation unit.
// Reserve a guard after the requested size, including any alignment padding.
float4 shared_vectors[(HOST_BYTES + 15) / 16 + 1];
float2 staged_plane[(HOST_BYTES + 7) / 8 + 1];
unsigned seen[(HOST_BYTES + 3) / 4 + 1];
}

#if defined(FAST_VPROD_ON) && K_PHASE == 0 && !defined(SH_ANGLE_BINS)
#include "cuda_plan.h"
#else
#define atomicOr(p, n) __atomic_fetch_or(p, n, __ATOMIC_RELAXED)
#define atomicAdd(p, n) __atomic_fetch_add(p, n, __ATOMIC_RELAXED)
#endif
#include "kernel.cu"

template <class T> static bool guarded(const T &storage) {
    const auto *bytes = reinterpret_cast<const unsigned char *>(&storage);
    for (size_t j = HOST_BYTES; j < sizeof(storage); ++j)
        if (bytes[j] != 0xff)
            return false;
    return true;
}

static void poison_shared() {
    std::memset(shared_vectors, 0xff, sizeof(shared_vectors));
    std::memset(staged_plane, 0xff, sizeof(staged_plane));
    std::memset(seen, 0xff, sizeof(seen));
}

static bool guards_intact() {
    return guarded(shared_vectors) && guarded(staged_plane) && guarded(seen);
}

extern "C" __attribute__((visibility("default"))) int
execute(const char *name, int threads, int columns, int rows, int count, void **args) {
    Launch launch{threads, columns, rows, count, args};
    if constexpr (HOST_BYTES > 0) {
        launch.prepare = poison_shared;
        launch.intact = guards_intact;
    }
#define HOST_ENTRY(fn) if (std::strcmp(name, #fn) == 0) return launch(fn)
#ifndef FAST_VPROD_ON
    HOST_ENTRY(sos_fused);
#endif
#ifdef PROD
    HOST_ENTRY(sos_vprod);
#endif
#if defined(FL_SPLIT_ON) && defined(LAUNCH_RAY_LIMIT)
    HOST_ENTRY(fl_project);
#endif
#ifdef FAST_VPROD_ON
    HOST_ENTRY(vp_c0cp_chunk);
    HOST_ENTRY(sos_fast_slim);
#ifdef SH_ANGLE_BINS
    HOST_ENTRY(sh_direction_table);
#if K_PHASE == 2
    HOST_ENTRY(query_owners);
#else
    HOST_ENTRY(sh_project);
    HOST_ENTRY(sos_slim_proj);
#endif
#elif K_PHASE == 2
    HOST_ENTRY(sh_query_ray);
#else
    HOST_ENTRY(vp_count);
    HOST_ENTRY(vp_scatter);
    HOST_ENTRY(vp_rstart);
    HOST_ENTRY(vp_fill_cell);
    HOST_ENTRY(vp_point_ray);
    HOST_ENTRY(vp_flags);
    HOST_ENTRY(vp_visitors);
    HOST_ENTRY(vp_cells);
    HOST_ENTRY(vp_blocks);
    HOST_ENTRY(sos_vprod_y);
    HOST_ENTRY(sos_vprod_direct);
    HOST_ENTRY(sos_slim_proj);
#endif
#endif
#undef HOST_ENTRY
    return 3;
}
