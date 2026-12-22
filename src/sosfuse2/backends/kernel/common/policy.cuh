#pragma once

// Launch-role policy, ABI tail selectors, and optional section-clock instrumentation
// for the general / KSPLIT transport kernel (fused_transport.cu) and first_light.cu.
// Fast warm kernels (fast_warm.cu, fast_producers.cu, projection.cu) do not need this header.

#include "config.cuh"

// Phase 0 uses global moment rows for first light, split rays, and fast or FW15 warm launches.
#if K_PHASE == 0 && (K_FIRST || defined(WARM_RAYSPLIT) || FW == 15 || defined(FAST_WARM))
#define ACC_IN_GLOBAL
#endif

// Longest-path-first cell scheduling; FW15 warm also splits each cell across SPLIT_S blocks.
#if !K_FIRST && !(defined(WARM_RAYSPLIT) && K_PHASE == 0)
#define LPT_ACTIVE
#endif
#if defined(LPT_ACTIVE) && FW == 15 && (defined(STRATO) || !defined(EXP_SECTION_CLOCKS))
#define SPLIT_ACTIVE
#endif
#define SPLIT_S 2

#if K_PHASE == 0 && ((K_FIRST && !defined(EXP_SECTION_CLOCKS)) || (!K_FIRST && defined(WARM_RAYSPLIT)))
#define FL_SPLIT_ON
#endif

#if K_FIRST && (K_PHASE == 0 || defined(FAST_FIRST))
#define SOS_LAUNCH_BOUNDS __launch_bounds__(256, 2)
#else
#define SOS_LAUNCH_BOUNDS
#endif

// Optional per-section cycle counters (only compiled with -DEXP_SECTION_CLOCKS).
#ifdef EXP_SECTION_CLOCKS
#define SECTION_PARAM , unsigned long long *section_clocks
#define SECTION_BEGIN()                                                                            \
    if (lane == 0) {                                                                               \
        section_begin = clock64();                                                                 \
    }
#define SECTION_BEGIN_IF(cond)                                                                     \
    if (lane == 0 && (cond)) {                                                                     \
        section_begin = clock64();                                                                 \
    }
#define SECTION_END(k)                                                                             \
    if (lane == 0) {                                                                               \
        section_cycles[k] += clock64() - section_begin;                                            \
    }
#define SECTION_END_IF(k, cond)                                                                    \
    if (lane == 0 && (cond)) {                                                                     \
        section_cycles[k] += clock64() - section_begin;                                            \
    }
#define SECTION_SYNC(op)                                                                           \
    do {                                                                                           \
        unsigned long long barrier_begin = 0;                                                      \
        if (lane == 0)                                                                             \
            barrier_begin = clock64();                                                             \
        op;                                                                                        \
        if (lane == 0)                                                                             \
            section_cycles[6] += clock64() - barrier_begin;                                        \
    } while (0)
#else
#define SECTION_PARAM
#define SECTION_BEGIN()
#define SECTION_BEGIN_IF(cond)
#define SECTION_END(k)
#define SECTION_END_IF(k, cond)
#define SECTION_SYNC(op) op
#endif

// Single source of truth for compile-time transport path selection.
struct TransportPolicy : ProfilePolicy {
#ifdef SLIM_RAYS
    static constexpr bool slim_rays = true;
#else
    static constexpr bool slim_rays = false;
#endif
#ifdef SH_COMBINE
    static constexpr bool combined_sh = true;
#else
    static constexpr bool combined_sh = false;
#endif
#ifdef SINV
    static constexpr bool column_records = true;
#else
    static constexpr bool column_records = false;
#endif
#ifdef GROUND_SH_L
    static constexpr bool ground_sh = true;
#else
    static constexpr bool ground_sh = false;
#endif
#ifdef LAUNCH_RAY_LIMIT
    static constexpr bool ray_limit = true;
#else
    static constexpr bool ray_limit = false;
#endif
#ifdef SLIM_RAYDUMP
    static constexpr bool ray_dump = true;
#else
    static constexpr bool ray_dump = false;
#endif
#ifdef FAST_WARM
    static constexpr bool fast_warm = true;
#else
    static constexpr bool fast_warm = false;
#endif
#ifdef FAST_FIRST
    static constexpr bool fast_first = true;
#else
    static constexpr bool fast_first = false;
#endif
#ifdef LAYERED_AIR
    static constexpr bool layered_air = true;
#else
    static constexpr bool layered_air = false;
#endif

    // The same flags guard the optional arguments in sos_fused.
#ifdef ACC_IN_GLOBAL
    static constexpr bool global_accum = true;
#else
    static constexpr bool global_accum = false;
#endif
#ifdef LPT_ACTIVE
    static constexpr bool queue_cells = true;
#else
    static constexpr bool queue_cells = false;
#endif
#ifdef SPLIT_ACTIVE
    static constexpr bool split_cells = true;
#else
    static constexpr bool split_cells = false;
#endif
#ifdef FL_SPLIT_ON
    static constexpr bool split_rays = true;
#else
    static constexpr bool split_rays = false;
#endif

    // Split passes write columns (record), produce corner radiance (producer)
    // or read it back (consumer). Only the consumer emits projected light.
#ifdef RECORD
    static constexpr bool record = true;
#else
    static constexpr bool record = false;
#endif
#ifdef PROD
    static constexpr bool producer = true;
#else
    static constexpr bool producer = false;
#endif
#ifdef SLIM
    static constexpr bool consumer = true;
#else
    static constexpr bool consumer = false;
#endif

    static constexpr bool warm = !K_FIRST;
    static constexpr bool batched_points = (strato || fast_warm) && warm;
    static constexpr bool thin_layers = (strato || fast_warm) && FW == 15 && warm;
    static constexpr bool reduce_scatter = (strato || fast_warm) && FW == 15;
    static constexpr bool ground_fused = strato && K_FIRST && (K_PHASE == 0 || K_PHASE == 2);
    static constexpr bool sort_rays = batched_points && queue_cells;
    static constexpr bool no_sh = consumer || record;
    static constexpr bool no_output = producer || record;
    static constexpr bool preload = column_records && consumer && (strato && FW == 15);
    static constexpr int batch_size = fast_warm ? FAST_BATCH : 16;
    static constexpr int sample_stride = slim_rays ? 2 : 1;
    static constexpr int source_rows = strato ? SRC_ROWS_ST : SRC_ROWS;
};
