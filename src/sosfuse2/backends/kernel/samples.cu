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
    float val[TW][4];
    float c32[4][TW], att[TW];
};
static_assert(sizeof(PointData) == 300
#ifdef STRATO
                                       + 8
#endif
              ,
              "E_POINTDATA_LAYOUT");
static_assert(sizeof(Sample) == 300 + 36 * TW
#ifdef STRATO
                                    + 8 + 16 * TW
#endif
              ,
              "E_SAMPLE_LAYOUT");

// Generate one harmonic order from its diagonal. fl_project writes a full
// triangular row, sh_project writes contiguous degrees for the current order.
// Preserve the explicit FMA in the tiled projectors even under --fmad=false.
template <bool Contiguous, bool Fused>
__device__ __forceinline__ void
projection_column(float *out, int m, float mu, float z0, float scale, float root,
                  const float *aa, const float *bb) {
    out[Contiguous ? 0 : ix(m, m)] = scale * z0;
    if (m == SH_L)
        return;
    float z1 = (root * mu) * z0;
    out[Contiguous ? 1 : ix(m + 1, m)] = scale * z1;
    for (int l = m + 2; l <= SH_L; ++l) {
        const int k = ix(l, m);
        const float z2 = Fused ? fmaf(aa[k] * mu, z1, -(bb[k] * z0))
                               : (aa[k] * mu) * z1 - bb[k] * z0;
        out[Contiguous ? l - m : k] = scale * z2;
        z0 = z1;
        z1 = z2;
    }
}

template <bool Fused = false>
__device__ __forceinline__ void
sh_basis(float mu, float st, int lane, float *y, const float *aa, const float *bb, const float *dd) {
    mu = clip(mu, -1.f, 1.f);
    for (int m = lane; m <= SH_L; m += 32) {
        float diag = Fused ? 0.28209479177387814f : 1 / sqrtf(4 * PI);
        for (int j = 1; j <= m; ++j)
            diag = (diag * dd[j]) * st;
        const float scale = m ? (Fused ? 1.4142135623730951f : sqrtf(2.f)) : 1.f;
        const float root = m < SH_L ? sqrtf(Fused ? fmaf(2.f, (float)m, 3.f) : 2.f * m + 3) : 0.f;
        projection_column<false, Fused>(y, m, mu, diag, scale, root, aa, bb);
    }
}

// The polar direction has no preferred azimuth. Its nonzero orders vanish
// through the diagonal factor st, so cos(phi) = 1 is well defined here.
__device__ __forceinline__ float projection_azimuth(float x, float st) {
    return st > 1e-12f ? clip(x / st, -1.f, 1.f) : 1.f;
}

template <bool Fused = false>
__device__ __forceinline__ void projection_cosines(float *out, float x, float st) {
    const float cp = projection_azimuth(x, st);
    out[0] = 1.f;
    out[1] = cp;
    for (int m = 2; m <= SH_L; ++m)
        out[m] = Fused ? fmaf(2.f * cp, out[m - 1], -out[m - 2])
                       : (2.f * cp) * out[m - 1] - out[m - 2];
}

template <bool Fused = false>
__device__ __forceinline__ float
ground_weight(const float *target, const float *d, float weight) {
    float up = 0.f;
    for (int k = 0; k < 3; ++k)
        up = Fused ? fmaf(target[3 * k + 2], d[k], up) : up + target[3 * k + 2] * d[k];
    return weight * fmaxf(0.f, up);
}

// A single wavelength of a ray, either in this block's shared tile or
// published by another block. Only the latter must bypass the local L1.
template <bool Published> struct ProjectionRay {
    const float *components;

    __device__ __forceinline__ float read(int k) const {
        if constexpr (Published)
            return __ldcg(components + k);
        return components[k];
    }
    __device__ __forceinline__ float trace() const { return (read(0) + read(1)) + read(2); }

    __device__ __forceinline__ float
    moment(int row, float weight, const float *basis, const float *cosines) const {
        if (row < 4)
            return read(row) * weight;
        const int mode = row - 4;
        return (trace() * weight) * (basis[mode] * cosines[LM.m[mode]]);
    }
};
#endif // !LUT_ONLY
