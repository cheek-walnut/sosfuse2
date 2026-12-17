// ---- Transport policy ----
// Read configuration.cu for the preprocessor switches that select launch arguments.
// TransportPolicy selects the matching paths inside device functions.
// Check solve/transport_launch.py when changing a phase or a split role.

#ifndef LUT_ONLY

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
#ifdef EXP_SECTION_CLOCKS
    static constexpr bool clocks = true;
#else
    static constexpr bool clocks = false;
#endif
#ifdef GROUND_SH_L
    static constexpr bool ground_sh = true;
#else
    static constexpr bool ground_sh = false;
#endif
#ifdef WARM_RAYSPLIT
    static constexpr bool warm_raysplit = true;
#else
    static constexpr bool warm_raysplit = false;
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
    static constexpr bool warm = !K_FIRST;
    static constexpr bool batched_points = (strato || fast_warm) && warm;
    static constexpr bool thin_layers = (strato || fast_warm) && FW == 15 && warm;
    static constexpr bool reduce_scatter = (strato || fast_warm) && FW == 15;
    static constexpr bool ground_fused = strato && K_FIRST && (K_PHASE == 0 || K_PHASE == 2);
    static constexpr bool global_accum =
        (K_FIRST || warm_raysplit || (warm && (fast_warm || FW == 15))) && K_PHASE == 0;
    static constexpr bool split_rays =
        (!clocks && K_FIRST && K_PHASE == 0) || (warm_raysplit && warm && K_PHASE == 0);
    static constexpr bool sort_rays = batched_points && !(warm_raysplit && K_PHASE == 0);
    static constexpr bool queue_cells = warm && !(warm_raysplit && K_PHASE == 0);
    static constexpr bool split_cells = queue_cells && FW == 15 && (strato || !clocks);
    static constexpr bool no_sh = NOSH_ON;
    static constexpr bool no_output = NOOUT_ON;
    static constexpr bool producer = PROD_ON;
    static constexpr bool record = REC_ON;
    static constexpr bool consumer = SLIM_ON;
    static constexpr bool preload = column_records && consumer && (strato && FW == 15);
    static constexpr int batch_size = fast_warm ? FAST_BATCH : 16;
    static constexpr int sample_stride = slim_rays ? 2 : 1;
    static constexpr int source_rows = strato ? SRC_ROWS_ST : SRC_ROWS;
};
#endif // !LUT_ONLY
