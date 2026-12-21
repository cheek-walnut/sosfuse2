// ---- Ray setup and record access ----
// Start with RayState and ColumnRecord in transport.cu. Each warp traces one ray.
// The sample_view overloads choose the point storage for the current batch.
// Compare source initialization and ray geometry with numpy_reference.py (_transport, frame_terms).

#ifndef LUT_ONLY

template <class Record>
__device__ __forceinline__ ColumnRecord &
Transport<Record>::column_record(uint32_t seg, int64_t ray, int step) const {
    return column_rows[(int64_t)(seg - ray) * nq + step];
}

template <class Record>
__device__ __forceinline__ float *
Transport<Record>::aerosol_record(uint32_t seg, int64_t ray, int step, int corner) const {
    return slim_aero + ((((int64_t)(seg - ray) * nq + step - slim_base) * 4 + corner) * AERO_W);
}

// The compact consumer reads its batch directly. Other batched roles copy
// only PointData into the persistent sample; the caller publishes the copy.
template <class Record>
__device__ __forceinline__ CompactSampleView
Transport<Record>::sample_view(PointM2 *batch, Record *, int step0, int sample) {
    return CompactSampleView(batch[sample - step0]);
}

template <class Record>
__device__ __forceinline__ WarmSampleView
Transport<Record>::sample_view(WarmPoint *batch, Record *, int step0, int sample) {
    return WarmSampleView(batch[sample - step0]);
}

template <class Record>
__device__ __forceinline__ FullSampleView<Record>
Transport<Record>::sample_view(PointData *batch, Record *s, int step0, int sample) {
    if constexpr (TransportPolicy::batched_points) {
        const int *source = (const int *)&batch[sample - step0];
        int *dest = (int *)static_cast<PointData *>(s);
        for (int k = lane; k < (int)(sizeof(PointData) / 4); k += 32)
            dest[k] = source[k];
    }
    return FullSampleView<Record>(*s);
}


// A complete warp traces one ray. Scratch belongs to this warp until the
// caller's warp/block barrier; shared radiance is published before return.
template <class Record>
__device__ __forceinline__ void
Transport<Record>::trace_ray(int cell, int64_t ray, const float *p, const float *target,
                             const float *B, float *y, float *rad, float *rc, float *cd) {
    RayState r;
    r.p = p;
    r.B = B;
    r.y = y;
    r.rad = rad;
    r.rc = rc;
    r.cd = cd;

    r.d = dirs + 3 * ray;
    if (lane == 0) {
        frame->global_st = hypotf(r.d[0], r.d[1]);
        frame->project(target, r.d, B);
    }
    SECTION_SYNC(__syncwarp());
    r.global_st = frame->global_st;
    // pu is fixed for the ray; the warm path reuses register copies.
    r.pu_r[0] = frame->pu[0];
    r.pu_r[1] = frame->pu[1];
    r.pu_r[2] = frame->pu[2];
    r.pu_r[3] = frame->pu[3];
    SECTION_BEGIN()
    if constexpr ((!TransportPolicy::split_rays || !K_FIRST) && !TransportPolicy::slim_rays &&
                  !(TransportPolicy::ground_fused && K_PHASE == 2)) {
        sh_basis(r.d[2], r.global_st, lane, r.y, aa, bb, dd);
    }
    SECTION_END(2)
    if (lane == 0) {
        if constexpr (!TransportPolicy::split_rays)
            projection_cosines(r.cd, r.d[0], r.global_st);
        for (int k = 0; k < 4 * TW; k++) {
            r.rad[k] = 0;
            if constexpr (!TransportPolicy::fast_warm)
                r.rc[k] = 0;
        }
    }
    SECTION_SYNC(__syncwarp());

    // Per-lane extinction rows of the column-record attenuation are constant over the ray:
    // read them once.

    if constexpr (TransportPolicy::preload) {
        const int rw = TransportPolicy::slim_rays ? lane & 15 : lane;
        if (rw < TW) {
            for (int k = 0; k < NCOMP; ++k)
                r.ray_ext[k] = ext[k * FW + GW(rw)];
            r.ray_st_ext = st_ext[GW(rw)];
        }
    }

    // Simpson prefix state of lane w<TW (numpy_reference.py SimpsonPrefix): panel start
    // (local coordinate, extinction) and the segment sum.

    if constexpr (first)
        r.sunphase = hg(r.d[2], aerosol_g);

    if constexpr (TransportPolicy::strato)
        if (first && lane < TW)
            r.strato_sunphase = mie_phase(r.d[2], GW(lane), st_chi);

    if (lane < nq && nq <= 32) {
        r.gu_l = gu[lane];
        r.gw_l = gw[lane];
    }
    integrate_segments(r, ray);
    if constexpr (TransportPolicy::warm) {
        if (lane < TW) {
#pragma unroll
            for (int k = 0; k < 4; k++)
                r.rad[4 * lane + k] = r.lane_rad[k];
        }
        __syncwarp();
    }
    boundary_and_query(ray, frame->pu, r.rad);

    if constexpr (TransportPolicy::column_records && TransportPolicy::ray_dump) {
        // KSPLIT=3 VERIFY: this ray's final radiance (slim_dump argument; header int64 [5] =
        // chunk first ray), as SLIM_RAYS publishes it.
        if (phase != 2) {
            __syncwarp();
            float *dump_ = slim_dump + (ray - ((const int64_t *)query)[5]) * 4 * TW;
            for (int k = lane; k < 4 * TW; k += 32)
                dump_[k] = r.rad[k];
        }
    }
}

// The general and batched first-light paths use the same Rayleigh and aerosol
// source. A second aerosol layer adds its beam after the first four components.
__device__ __forceinline__ void first_source(float *value, const float *pu, const float *direct,
                                             float mix, float ray, float beam, float strato_beam) {
#pragma unroll
    for (int k = 0; k < 4; ++k)
        value[k] = ray * (mix * (float)(3 / (8 * PI)) * direct[k] +
                          (1.f - mix) * (float)(1 / (8 * PI)) * pu[k]) + (beam * pu[k]) / 2.f;
    if constexpr (ProfilePolicy::strato) {
#pragma unroll
        for (int k = 0; k < 4; ++k)
            value[k] += (strato_beam * pu[k]) / 2.f;
    }
}

// First-light direct/ground source, or reset the warm interpolation state.
template <class Record>
__device__ __forceinline__ void
Transport<Record>::initialize_wave(RayState &r, int w) {
    if constexpr (TransportPolicy::warm) {
        r.lane_log = r.lane_wg = r.lane_am = 0;
        for (int k = 0; k < 4; k++)
            r.lane_val[k] = 0;
    } else {
        Record &s = samples[warp];
        float od = 0;
        for (int k = 0; k < NCOMP; k++)
            od += s.sc[k] * ext[k * FW + GW(w)];
        if constexpr (TransportPolicy::strato) {
            od += s.st_sc * st_ext[GW(w)];
        }
        float sun = s.lit ? expf(-od) : 0.f, ga = s.c32[0][w];
        float phase_value = r.sunphase;
        if constexpr (TransportPolicy::tropo_mie)
            phase_value = tropo_phase(r.d[2], GW(w), asca + FW);
        float beam = (s.prof[1] * asca[GW(w)]) * (sun * phase_value + ga),
              ray = (sun * s.prof[0]) * ext[GW(w)];
        float strato_beam = 0.f;
        if constexpr (TransportPolicy::strato)
            strato_beam = (s.st_prof * st_sca[GW(w)]) * (sun * r.strato_sunphase + s.st_c32[0][w]);
        first_source(s.val[w], frame->pu, frame->direct, mix, ray, beam, strato_beam);
    }
}

template <class Record>
__device__ __forceinline__ void
Transport<Record>::initialize_source(RayState &r, const SampleLane &ownership) {
    if constexpr (TransportPolicy::warm || TransportPolicy::strato) {
        if (ownership.active)
            initialize_wave(r, ownership.wave);
    } else if (lane == 0) {
        for (int w = 0; w < TW; ++w)
            initialize_wave(r, w);
    }
}
#endif // !LUT_ONLY
