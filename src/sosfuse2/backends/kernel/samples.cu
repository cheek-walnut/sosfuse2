// ---- Sample records and SH basis ----
// Read configuration.cu for the dimensions of the shared sample and the SH basis.
// PointData holds geometry. Sample adds the scratch used while tracing a ray.
// Compare point fields with numpy_reference.py (sample) and projection sums with _project.

#ifndef LUT_ONLY

// Neumaier summation preserves small terms when the new term dominates the partial.
struct ProjectionSum {
    float sum, error;
    __device__ void add(float v) {
        const float next = sum + v;
        error += fabsf(sum) >= fabsf(v) ? (sum - next) + v : (v - next) + sum;
        sum = next;
    }
    __device__ float value() const { return sum + error; }
};
struct PointData {
    float T[16], cm[33], sw[4], prof[NCOMP], h, ds, cs;
    float mu, exd, eyd, sc[NCOMP];
    int cell[4], ir, lit;
#ifdef STRATO
    float st_prof, st_sc;
#endif
};
struct Sample : PointData {
#ifdef STRATO
    float st_c32[4][TW];
#endif
    float val[TW][4], logs[TW];
    uint32_t positive;
    float c32[4][TW], att[TW];
};
static_assert(sizeof(PointData) == 300
#ifdef STRATO
                                       + 8
#endif
              ,
              "E_POINTDATA_LAYOUT");
static_assert(sizeof(Sample) == 304 + 40 * TW
#ifdef STRATO
                                    + 8 + 16 * TW
#endif
              ,
              "E_SAMPLE_LAYOUT");
// Copy only fields actually written by point(). Inactive first-light fields
// are deliberately not read; persistent c32/cache/val/log/att never move.
template <class Record, class Point>
__device__ __forceinline__ void copy_point(Record &s, const Point &q, bool first) {
    for (int k = 0; k < 16; k++)
        s.T[k] = q.T[k];
    for (int k = 0; k < 33; k++)
        s.cm[k] = q.cm[k];
    for (int k = 0; k < 4; k++) {
        s.sw[k] = q.sw[k];
        s.cell[k] = q.cell[k];
    }
    for (int k = 0; k < NCOMP; k++)
        s.prof[k] = q.prof[k];
    s.h = q.h;
    s.ds = q.ds;
    s.cs = q.cs;
    s.ir = q.ir;
    if (first) {
        s.mu = q.mu;
        s.exd = q.exd;
        s.eyd = q.eyd;
        s.lit = q.lit;
        for (int k = 0; k < NCOMP; k++)
            s.sc[k] = q.sc[k];
    }
    if constexpr (ProfilePolicy::strato) {
        s.st_prof = q.st_prof;
        if (first)
            s.st_sc = q.st_sc;
    }
}
__device__ void sh_basis(float mu, float st, int lane, float *y, const float *aa, const float *bb,
                         const float *dd) {
    mu = clip(mu, -1.f, 1.f);
    for (int m = lane; m <= SH_L; m += 32) {
        float diag = 1 / sqrtf(4 * PI);
        for (int j = 1; j <= m; j++)
            diag = (diag * dd[j]) * st;
        float mult = m ? sqrtf(2.f) : 1.f, z0 = diag;
        y[ix(m, m)] = (float)(mult * z0);
        if (m < SH_L) {
            float z1 = (sqrtf(2.f * m + 3) * mu) * z0;
            y[ix(m + 1, m)] = (float)(mult * z1);
            for (int l = m + 2; l <= SH_L; l++) {
                int k = ix(l, m);
                float z2 = (aa[k] * mu) * z1 - bb[k] * z0;
                y[k] = (float)(mult * z2);
                z0 = z1;
                z1 = z2;
            }
        }
    }
}
// The profile is evaluated by one function, profile_at, for
// the quadrature nodes (point()) and the Simpson optical-depth prefix (segment ends, panel
// midpoints); numpy_reference.py profile_at, extinction_profile, SimpsonPrefix use the same
// profiles. Panel widths and midpoints are computed within the segment.
#endif // !LUT_ONLY
