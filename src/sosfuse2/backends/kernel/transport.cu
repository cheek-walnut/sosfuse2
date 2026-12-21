// ---- Fused transport ----
// Start with TransportPolicy in policy.cu and the point accessors in sample_views.cu.
// Follow sos_fused to run, then trace_ray for one warp. See sh_layout.py for shared storage.
// Compare the ray integral and cell projection with _transport and _project in numpy_reference.py.

#ifndef LUT_ONLY

// One KSPLIT quadrature point. The record pass assigns one unit-basis wave to each slot.
struct ColumnRecord {
    static constexpr int header_words = 16;
    static constexpr int strato_slot = NCOMP;
    static constexpr int width = strato_slot + 1;

    static __device__ __forceinline__ ColumnRecord *rows(float *query) {
        return reinterpret_cast<ColumnRecord *>(query + header_words);
    }
    __device__ __forceinline__ void write_basis(int wave, float mid) {
        if (wave < width)
            values[wave] = mid;
    }
    __device__ __forceinline__ float component(int k) const { return values[k]; }
    __device__ __forceinline__ float stratosphere() const { return values[strato_slot]; }
    __device__ __forceinline__ void preload_from(const ColumnRecord &row) {
#pragma unroll
        for (int k = 0; k < width; ++k)
            values[k] = row.values[k];
    }

  private:
    float values[width];
};

// Lane 0 writes one frame per warp. The caller publishes it with a warp barrier
// before other lanes read the local direction, projector or direct-light tensor.
struct RayFrame {
    float global_st;
    float dl[3], pu[4], sun[3], direct[4];

    __device__ __forceinline__ void project(const float *target, const float *d, const float *B) {
        for (int j = 0; j < 3; ++j) {
            float x = 0.f;
            for (int k = 0; k < 3; ++k)
                x += target[3 * k + j] * d[k];
            dl[j] = x;
        }
        pu[0] = 1.f - dl[0] * dl[0];
        pu[1] = 1.f - dl[1] * dl[1];
        pu[2] = 1.f - dl[2] * dl[2];
        pu[3] = -dl[0] * dl[2];
        const float sun_dot = (dl[0] * B[6] + dl[1] * B[7]) + dl[2] * B[8];
        for (int k = 0; k < 3; ++k)
            sun[k] = B[6 + k] - dl[k] * sun_dot;
        direct[0] = (pu[0] - sun[0] * sun[0]) / 2.f;
        direct[1] = (pu[1] - sun[1] * sun[1]) / 2.f;
        direct[2] = (pu[2] - sun[2] * sun[2]) / 2.f;
        direct[3] = (pu[3] - sun[0] * sun[2]) / 2.f;
    }
};
static_assert(sizeof(RayFrame) == RAY_CONST_F * sizeof(float), "E_RAY_FRAME_LAYOUT");

// The launch ABI is normalized once here. Optional inputs are never read by an
// inactive compile-time role; no device allocation or record layout changes.
struct TransportInputs {
    int cells = 0;
    int nh = 0;
    int nc = 0;
    int nq = 0;
    int nsh = 0;
    int nsx = 0;
    int first_arg = 0;
    int phase_arg = 0;
    int boundary_arg = 0;
    const int64_t *cell_off = nullptr;
    const float *starts = nullptr;
    const float *targets = nullptr;
    const float *dirs = nullptr;
    const float *weights = nullptr;
    const uint32_t *edge_off = nullptr;
    const PathEdge *edges = nullptr;
    const RayGeometry *ray_geometry = nullptr;
    const uint16_t *lower = nullptr;
    const int32_t *end_j = nullptr;
    const float *end_f = nullptr;
    const float *end_col = nullptr;
    const uint8_t *hits = nullptr;
    const float *gu = nullptr;
    const float *gw = nullptr;
    const float *aa = nullptr;
    const float *bb = nullptr;
    const float *dd = nullptr;
    const float *h = nullptr;
    const float *chi = nullptr;
    const float *hr = nullptr;
    const float *ha = nullptr;
    const float *ext = nullptr;
    const float *asca = nullptr;
    const float *sun_h = nullptr;
    const float *sun_col = nullptr;
    const float *gm = nullptr;
    const int64_t *goff = nullptr;
    const float *gdir = nullptr;
    const float *gval = nullptr;
    float height = 0;
    float aerosol_g = 0;
    float mix = 0;
    float albedo = 0;
    const float *src = nullptr;
    const float *boundary = nullptr;
    float *moments = nullptr;
    float *moment_error = nullptr;
    float *flux = nullptr;
    float *query = nullptr;
    float *slim_aero = nullptr;
    int2 *vp_records = nullptr;
    float *slim_dump = nullptr;
    const float *src_sh = nullptr;
    const float *st_ext = nullptr;
    const float *st_sca = nullptr;
    const float *st_chi = nullptr;
    const float *st_density = nullptr;
    const float *st_sun_col = nullptr;
    const float *st_end_col = nullptr;
    float st_center = 0;
    float st_sigma = 0;
    float st_norm = 0;
    const float *profile_table = nullptr;
    int profile_mask = 0;
    float air_surface = 0;
    const int *cell_order = nullptr;
    float *split_scratch = nullptr;
    ProjectionSum *split_flux = nullptr;
    int *split_count = nullptr;
#ifdef EXP_SECTION_CLOCKS
    unsigned long long *section_clocks = nullptr;
#endif
    float *ray_rads = nullptr;
    int *ray_sync = nullptr;
};

template <class Record> struct Transport : TransportInputs {
    static constexpr int first = K_FIRST, phase = K_PHASE, with_boundary = K_BOUNDARY;
    int tid, lane, warp, nwarps;
    ProfileParams profile;
    ExtinctionParams optics;
    int sinv_mode = 0;
    ColumnRecord *column_rows = nullptr;
    int64_t slim_base = 0;
    LayerMask live_a{~0ull, ~0ull}, live_s{~0ull, ~0ull};
#ifdef EXP_SECTION_CLOCKS
    unsigned long long section_cycles[8] = {}, section_begin = 0, total_begin = 0;
#endif
    Record *samples = nullptr;
    RayFrame *frame;
    float *ground_phase = nullptr;
    float *cell_B = nullptr, *warm_cm = nullptr, *warm_c32 = nullptr;
    FirstPoint *fpts = nullptr;
    PanelSample *first_panels = nullptr;
    float *fB = nullptr;
    using PtBatch = typename SelectType<
        TransportPolicy::slim_rays, PointM2,
        typename SelectType<TransportPolicy::fast_warm, WarmPoint, PointData>::type>::type;
    PtBatch *pts = nullptr;
    struct RayOrder {
        unsigned char key[256], permutation[256];
    };
    RayOrder *order = nullptr;

    // Record addressing and sample views are defined in transport_ray.cu.
    __device__ __forceinline__ ColumnRecord &column_record(uint32_t seg, int64_t ray,
                                                           int step) const;
    __device__ __forceinline__ float *aerosol_record(uint32_t seg, int64_t ray, int step,
                                                     int corner) const;
    __device__ __forceinline__ CompactSampleView sample_view(PointM2 *batch, Record *, int step0,
                                                             int sample);
    __device__ __forceinline__ WarmSampleView sample_view(WarmPoint *batch, Record *, int step0,
                                                          int sample);
    __device__ __forceinline__ FullSampleView<Record> sample_view(PointData *batch, Record *s,
                                                                  int step0, int sample);

    // ---- Ground sums of one sample ----
    struct GroundLookup {
        float a, b, f, value;
    };
    __device__ __forceinline__ GroundLookup ground_lookup(int64_t j, float mu, float exd, float aey,
                                                          float d0, float d1, float d2) const;
    __device__ __forceinline__ void tropo_ground(Record &s);
    __device__ __forceinline__ void strato_ground(Record &s);
    __device__ __forceinline__ void fused_ground(Record &s, float *y);
    __device__ __forceinline__ void first_light_ground(Record &s, float *y);

    // ---- Boundary light and query output ----
    __device__ __forceinline__ void boundary_and_query(int64_t ray, const float *pu, float *rad);

    // ---- Ray state, ray tracing and source start ----
    struct RayState {
        const float *p, *d;
        const float *B;
        float *y, *rad, *rc, *cd;
        float global_st, pu_r[4];
        float lane_rad[4] = {}, lane_rc[4] = {}, lane_val[4], lane_log, lane_wg, lane_am;
        float ray_ext[NCOMP] = {}, ray_st_ext = 0.f;
        float cache[4][TW] = {}, scache[4][TW];
        int tags[4] = {-1, -1, -1, -1};
        // tau_lane and tc_lane are the sum and correction across segments.
        // sp_t, sp_b and sp_acc track position, extinction and the within-segment prefix.
        float tau_lane = 0.f, tc_lane = 0.f;
        float sp_t = 0.f;
        float sp_b = 0.f, sp_acc = 0.f;
        float sunphase, strato_sunphase = 0.f;
        float gu_l = 0.f, gw_l = 0.f;
        float lane_mp[NCOMP] = {}, lane_mp_st = 0.f, lane_dt = 0.f;
    };
    struct SampleScratch {
        float paired[4] = {};
        float aero[4] = {}, rm[4][4] = {};
        ColumnRecord column{};
        float air[2] = {}, strato[2] = {};
    };
    __device__ __forceinline__ void trace_ray(int cell, int64_t ray, const float *p,
                                              const float *target, const float *B, float *y,
                                              float *rad, float *rc, float *cd);
    __device__ __forceinline__ void initialize_wave(RayState &r, int w);
    __device__ __forceinline__ void initialize_source(RayState &r, const SampleLane &ownership);

    // ---- Corner shading ----
    template <int Dst, int Src, class View>
    __device__ __forceinline__ void reuse_neighbor(RayState &r, const View &view) const;
    template <class View>
    __device__ __forceinline__ void reuse_neighbors(RayState &r, const View &view) const;
    template <class View>
    __device__ __forceinline__ void add_corner(RayState &r, const View &view, int corner, int w,
                                               const float *rm, float density, float aero, float strato) const;
    template <class View>
    __device__ __forceinline__ void shade_warm_corners(RayState &r, const SampleLane &owner,
                                                       const View &view) const;
    __device__ __forceinline__ float2 corner_aerosol(RayState &r, int corner, int cell, int ir) const;
    template <class View>
    __device__ __forceinline__ void shade_corners(RayState &r, SampleScratch &scratch, int64_t ray,
                                                  uint32_t seg, int step,
                                                  const SampleLane &ownership, const View &view);

    // ---- Attenuation, accumulation and segment integration ----
    __device__ __forceinline__ float column_depth(const RayState &r, const SampleScratch &scratch,
                                                  int64_t ray, uint32_t seg, int step, int w, float depth);
    template <class View>
    __device__ __forceinline__ void attenuate_sample(RayState &r, SampleScratch &scratch,
                                                     int64_t ray, uint32_t seg, int step, int step0,
                                                     const PathSegment &path,
                                                     const NodeWeights &node,
                                                     const SampleLane &ownership, const View &view);
    template <class View>
    __device__ __forceinline__ void consume_sample(RayState &r, int64_t ray, uint32_t seg, int step,
                                                   int step0, const PathSegment &path, const NodeWeights &node,
                                                   const SampleLane &ownership, const View &view);
    __device__ __forceinline__ void integrate_warm_batch(RayState &r, int64_t ray, uint32_t seg,
                                                          const PathSegment &path, int step0, int count,
                                                          float end_beta);
    __device__ __forceinline__ void integrate_piece(RayState &r, int64_t ray, uint32_t seg,
                                                     const PathSegment &path);
    __device__ __forceinline__ void integrate_segments(RayState &r, int64_t ray);

    // ---- Cell selection and shared memory ----
    struct SharedViews {
        int nm;
        float *acc, *error;
        ProjectionSum *ground;
        float *Y, *rads, *err, *cosdest;
    };
    __device__ __forceinline__ bool select_cell(int &cell, int &part) const;
    __device__ __forceinline__ void initialize_layers();
    __device__ __forceinline__ SharedViews bind_shared(int cell, int part, float *shared);
    __device__ __forceinline__ void initialize_outputs(int cell, const SharedViews &memory);

    // ---- Ray order, cell projection and ray publication ----
    __device__ __forceinline__ void schedule_window(int64_t window, int count);
    __device__ __forceinline__ int64_t ordered_ray(int64_t slot, int64_t window) const;
    __device__ __forceinline__ void project_completed_cell(int cell, int64_t ray_lo, int64_t cb,
                                                           int64_t ce, const SharedViews &memory,
                                                           const float *target, float *y,
                                                           float *cd);
    __device__ __forceinline__ void publish_ray(int cell, int64_t ray, int64_t ray_lo,
                                                const SharedViews &memory, const float *target,
                                                float *y, float *rad, float *cd);

    // ---- Fast first-light ray ----
    __device__ __forceinline__ void trace_fast_first_ray(int cell, int64_t ray, int64_t ray_lo);

    // ---- Cell loops and run ----
    __device__ __forceinline__ void trace_queued_rays(const SharedViews &memory);
    __device__ __forceinline__ void accumulate_round(int64_t round, int64_t end, int64_t window,
                                                     const SharedViews &memory,
                                                     const float *target);
    __device__ __forceinline__ void trace_cell_rays(int cell, int part, const SharedViews &memory);
    __device__ __forceinline__ void finish_split_cell(int cell, int part,
                                                      const SharedViews &memory);
    __device__ __forceinline__ void finish_cell(int cell, int split_part,
                                                const SharedViews &memory);
    __device__ __forceinline__ void run();
};
#endif // !LUT_ONLY
