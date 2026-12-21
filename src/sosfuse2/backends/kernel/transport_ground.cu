// ---- Ground and boundary contributions ----
// Read the phase helpers in ground.cu and the GroundLookup fields in transport.cu.
// Ground light enters at a sample. Boundary light enters once after the ray integral.
// Compare _transport and boundary_end_columns in numpy_reference.py.

#ifndef LUT_ONLY

// All lanes participate in ground lookup/shuffles. Lane w publishes the
// tropo/strato ground sums for wavelength w in the shared sample.
template <class Record>
__device__ __forceinline__ typename Transport<Record>::GroundLookup
Transport<Record>::ground_lookup(int64_t j, float mu, float exd, float aey, float d0, float d1,
                                 float d2) const {
    GroundLookup result{};
    const int w = lane & 15;
    if (w < TW) {
        float m0 = mu * d2 + exd * d0, m1 = aey * d1;
        const auto node = PhaseKnot::locate(lane < 16 ? m0 + m1 : m0 - m1, STRATO_LUT_BINS);
        result.a = st_chi[(33 + node.index) * FW + GW(w)];
        result.b = st_chi[(34 + node.index) * FW + GW(w)];
        result.f = node.fraction;
    }
    if (lane < TW)
        result.value = gval[j * FW + GW(lane)];
    return result;
}

// A Henyey-Greenstein phase value is shared across wavelengths. Mie needs
// one lookup per wavelength, so each lane reads its own table instead.
template <class Point>
__device__ __forceinline__ float ground_phase_at(const Point &s, const TransportInputs &in,
                                                const float *shared_phase, int64_t start,
                                                int slot, int w) {
    if constexpr (TransportPolicy::tropo_mie)
        return tropo_pair(s, in.gdir, start + slot, GW(w), in.asca + FW);
    return shared_phase[slot];
}

template <class Point>
__device__ __forceinline__ float tropo_ground_sum(const Point &s, const TransportInputs &in,
                                                 int lane, float *shared_phase) {
    float sum = 0.f;
    for (int corner = 0; corner < 4; ++corner) {
        const int cell = s.cell[corner];
        const int64_t end = in.goff[cell + 1];
        const float weight = s.sw[corner];
        for (int64_t start = in.goff[cell]; start < end; start += 32) {
            if constexpr (!TransportPolicy::tropo_mie) {
                const int64_t j = start + lane;
                if (j < end) {
                    const float m0 = s.mu * in.gdir[3 * j + 2] + s.exd * in.gdir[3 * j];
                    const float m1 = fabsf(s.eyd) * in.gdir[3 * j + 1];
                    shared_phase[lane] = (hg(clip(m0 + m1, -1.f, 1.f), in.aerosol_g) +
                                          hg(clip(m0 - m1, -1.f, 1.f), in.aerosol_g)) / 2.f;
                }
                __syncwarp();
            }
            if (lane < TW) {
                const int count = (int)min(end - start, (int64_t)32);
                const float *values = in.gval + start * FW + GW(lane);
                int k = 0;
                // The fast Mie path streams directions one at a time to limit register use.
                if constexpr (!(TransportPolicy::fast_first && TransportPolicy::tropo_mie)) {
                    for (; k + 8 <= count; k += 8) {
                        float light[8], phase[8];
#pragma unroll
                        for (int q = 0; q < 8; ++q) {
                            light[q] = values[(k + q) * FW];
                            phase[q] = ground_phase_at(s, in, shared_phase, start, k + q, lane);
                        }
#pragma unroll
                        for (int q = 0; q < 8; ++q)
                            sum += (weight * phase[q]) * light[q];
                    }
                }
                for (; k < count; ++k) {
                    const float phase = ground_phase_at(s, in, shared_phase, start, k, lane);
                    sum += (weight * phase) * values[k * FW];
                }
            }
            if constexpr (!TransportPolicy::tropo_mie)
                __syncwarp();  // all readers finish before the next batch overwrites shared_phase
        }
    }
    return sum;
}

template <class Record>
__device__ __forceinline__ void
Transport<Record>::tropo_ground(Record &s) {
    const float sum = tropo_ground_sum(s, *this, lane, ground_phase);
    if (lane < TW)
        s.c32[0][lane] = sum;
    __syncwarp();
}

template <class Record>
__device__ __forceinline__ void
Transport<Record>::strato_ground(Record &s) {

    int w = lane & 15;
    float st_acc = 0.f;
    const float pmu = s.mu, pexd = s.exd, paey = fabsf(s.eyd);
    for (int corner = 0; corner < 4; corner++) {
        int cc = s.cell[corner];
        const float swc = s.sw[corner];
        int64_t j = goff[cc], je = goff[cc + 1];
        GroundLookup current{};
        float d0 = 0.f, d1 = 0.f, d2 = 0.f;
        if (j < je) {
            current = ground_lookup(j, pmu, pexd, paey, gdir[3 * j], gdir[3 * j + 1],
                                    gdir[3 * j + 2]);
        }
        if (j + 1 < je) {
            d0 = gdir[3 * (j + 1)];
            d1 = gdir[3 * (j + 1) + 1];
            d2 = gdir[3 * (j + 1) + 2];
        }
        for (; j < je; j++) {
            const float a = current.a, b = current.b, f = current.f, gvj = current.value;
            if (j + 1 < je) {
                current = ground_lookup(j + 1, pmu, pexd, paey, d0, d1, d2);
            }
            if (j + 2 < je) {
                d0 = gdir[3 * (j + 2)];
                d1 = gdir[3 * (j + 2) + 1];
                d2 = gdir[3 * (j + 2) + 2];
            }
            float paired = 0.f;
            if (w < TW)
                paired = a + f * (b - a);
            float minus = __shfl_down_sync(0xffffffff, paired, 16);
            if (lane < TW) {
                float ph = (paired + minus) / 2.f;
                st_acc += (swc * ph) * gvj;
            }
        }
    }
    if (lane < TW)
        s.st_c32[0][lane] = st_acc;
    __syncwarp();
}

template <class Record>
__device__ __forceinline__ void
Transport<Record>::fused_ground(Record &s, float *y) {
    float accw = 0.f, st_acc = 0.f;
    if constexpr (TransportPolicy::ground_sh) {
        ground_sh_sums(s, lane, goff, gdir, gval, accw, st_acc);
    } else {
        if constexpr (TransportPolicy::split_rays || K_PHASE == 2) {
            // Split transport projects after the ray; phase 2 has no projection. Both
            // can borrow the warp's Y row.
            gf_sums(s, lane, y, goff, gdir, gval, st_chi, aerosol_g, accw, st_acc, asca + FW);
        } else {
            gf_sums(s, lane, ground_phase, goff, gdir, gval, st_chi, aerosol_g, accw, st_acc,
                    asca + FW);
        }
    }
    if (lane < TW) {
        s.c32[0][lane] = accw;
        s.st_c32[0][lane] = st_acc;
    }
    __syncwarp();
}

template <class Record>
__device__ __forceinline__ void
Transport<Record>::first_light_ground(Record &s, float *y) {
    if (first) {
        if constexpr (TransportPolicy::ground_fused)
            fused_ground(s, y);
        else {
            tropo_ground(s);
            if constexpr (TransportPolicy::strato)
                strato_ground(s);
        }
    }
}

// Lane 0 adds boundary light after the transport sum; phase 2 publishes
// the completed warp radiance without a cross-warp dependency.
template <class Record>
__device__ __forceinline__ void
Transport<Record>::boundary_and_query(int64_t ray, const float *pu, float *rad) {
    if (lane == 0 && !NOOUT_ON && with_boundary) {
        int j = end_j[ray];
        float f = end_f[ray];
        for (int w = 0; w < TW; w++) {
            float e = (1.f - f) * (float)boundary[j * FW + GW(w)];
            e += f * (float)boundary[(j + 1) * FW + GW(w)];
            float od = 0;
            for (int k = 0; k < NCOMP; k++)
                od += end_col[NCOMP * ray + k] * ext[k * FW + GW(w)];
            if constexpr (TransportPolicy::strato) {
                od += st_end_col[ray] * st_ext[GW(w)];
            }
            e *= expf(-od) * (float)hits[ray];
            for (int k = 0; k < (phase == 1 ? 3 : 4); k++)
                rad[4 * w + k] += (e * pu[k]) / 2.f;
        }
    }
    if (phase == 2) {
        SECTION_SYNC(__syncwarp());
        for (int k = lane; k < 4 * TW; k += 32)
            query[ray * 4 * FW + k] = rad[k];
    }
}
#endif // !LUT_ONLY
