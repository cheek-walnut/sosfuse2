// ---- Scalar helpers, profile grid and phase tables ----
// Start with the grid constants from foundation/top.py and the policies in configuration.cu.
// The lookup table builder shares this section with transport. LUT_ONLY stops after these helpers.
// Compare support limits, interpolation and phase functions with numpy_reference.py (profile_at, hg, mie_phase).

__device__ float clip(float x, float lo, float hi) {
    return fminf(hi, fmaxf(lo, x));
}
__device__ int search(const float *a, int n, float x) {
    int lo = 0, hi = n;
    while (lo < hi) {
        int m = (lo + hi) / 2;
        if (a[m] <= x)
            lo = m + 1;
        else
            hi = m;
    }
    return max(0, min(n - 2, lo - 1));
}
// The host supplies the boundary and the corresponding uniform profile grid.
#ifndef PROFILE_N
#define PROFILE_N 161
#endif
#ifndef PROFILE_INV
#define PROFILE_INV 2.f
#endif
#ifndef PROFILE_LAST
#define PROFILE_LAST 159
#endif
#ifndef TOP_KM
#define TOP_KM 80.f
#endif
#ifndef AIR_END_KM
#define AIR_END_KM TOP_KM
#endif
#ifndef LOWER_END_KM
#define LOWER_END_KM TOP_KM
#endif
#if PROFILE_LAST != PROFILE_N - 2
#error                                                                                             \
    "PROFILE_N, PROFILE_INV, PROFILE_LAST and TOP_KM must be defined together (PROFILE_LAST = PROFILE_N - 2)"
#endif
// Component support is closed at its upper endpoint. The default domain keeps
// its historical clipped-profile behavior; extended domains have finite support.
__device__ __forceinline__ bool support_extended() {
    return TOP_KM > LOWER_END_KM;
}
__device__ __forceinline__ float support_end(bool air) {
    return air ? AIR_END_KM : LOWER_END_KM;
}
__device__ __forceinline__ bool outside_support(float h, bool air) {
    return support_extended() && h > support_end(air);
}
__device__ __forceinline__ float support_value(float h, float value, bool air) {
    return outside_support(h, air) ? 0.f : value;
}
// The original shell intersections fix the side even if a computed altitude crosses it.
__device__ __forceinline__ float support_height(float h, bool above) {
    if (!support_extended())
        return h;
    return above ? fmaxf(h, nextafterf(LOWER_END_KM, TOP_KM)) : fminf(h, LOWER_END_KM);
}
__device__ __forceinline__ float profile_coordinate(float h) {
    float x = clip(h, 0.f, TOP_KM) * PROFILE_INV;
    return x;
}
// Each bit marks a live height layer. Beyond the two mask words, keep every layer.
__device__ __forceinline__ bool layer_live(unsigned long long lo, unsigned long long hi,
                                          int ir) {
    return ir < 64 ? (((lo >> ir) & 1ull) != 0)
                   : (ir < 128 ? (((hi >> (ir - 64)) & 1ull) != 0) : true);
}
__device__ float profile_value(float h, const float *table, int k) {
    if (outside_support(h, k == 0))
        return 0.f;
    float x = profile_coordinate(h);
    int i = min((int)x, PROFILE_LAST);
    float f = x - (float)i;
    return table[i * 3 + k] + f * (table[(i + 1) * 3 + k] - table[i * 3 + k]);
}
// With AEROSOL_2L the host appends seven parameters to the sun height grid.
// P = [bl_top-w/2, 1/w, a_bl, k_bl, a_ft, k_ft, bl_top] follows sun_h[0..nsh)
// (source_solver.Kernel.constants_device), so the kernel signature and launch argument lists do not
// change. Smoothstep blend of the boundary layer into the free troposphere over the width w.
__device__ __forceinline__ float aerosol_two_layer(float h, const float *P) {
    float x = clip((h - P[0]) * P[1], 0.f, 1.f), s = x * x * (3.f - 2.f * x);
    return (P[2] * expf(-h * P[3])) * (1.f - s) +
           (P[4] * expf(-(fmaxf(h, P[0]) - P[6]) * P[5])) * s;
}
__device__ int ix(int l, int m) {
    return l * (l + 1) / 2 + m;
}
__device__ float hg(float u, float g) {
    float den = fmaxf(1e-20f, (1.f + g * g) - (2.f * g) * u);
    return (1.f - g * g) / ((float)(4 * PI) * (den * sqrtf(den)));
}
#define STRATO_LUT_BINS 16384
// Evaluate the degree-32 phase expansion at a table node.
__device__ float strato_phase_node(float u, int w, const float *chi) {
    float p0 = 1.f, p1 = u, v = p0 * chi[w];
    v += p1 * chi[FW + w];
    for (int l = 2; l <= 32; l++) {
        float pn = ((float)(2 * l - 1) * u * p1 - (float)(l - 1) * p0) / (float)l;
        v += pn * chi[l * FW + w];
        p0 = p1;
        p1 = pn;
    }
    return v / (float)(4 * PI);
}
#ifdef STRATO
// Entry point strato_lut_build, section 2.
//   Compiled when: STRATO defined
//   Its section uses names of sections: 1
extern "C" __global__ void strato_lut_build(float *chi) {
    int k = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (k < (STRATO_LUT_BINS + 1) * FW) {
        int i = k / FW, w = k % FW;
        float u = -1.f + (float)i * (2.f / (float)STRATO_LUT_BINS);
        chi[33 * FW + k] = strato_phase_node(u, w, chi);
    }
}
#endif
// The two Mie tables use the same linear interpolation. Keep the natural
// alignment of a float so a knot can also live in a warp's ground scratch.
struct PhaseKnot {
    int index;
    float fraction;

    static __device__ PhaseKnot locate(float cosine, int bins) {
        const float x = (clip(cosine, -1.f, 1.f) + 1.f) * (float)(bins / 2);
        const int i = min((int)x, bins - 1);
        return {i, x - (float)i};
    }

    __device__ float read(const float *table, int w) const {
        const float a = table[index * FW + w], b = table[(index + 1) * FW + w];
        return a + fraction * (b - a);
    }
};
static_assert(sizeof(PhaseKnot) == 2 * sizeof(float) && alignof(PhaseKnot) == alignof(float),
              "E_PHASE_KNOT_LAYOUT");

__device__ float mie_phase(float u, int w, const float *chi) {
    return PhaseKnot::locate(u, STRATO_LUT_BINS).read(chi + 33 * FW, w);
}
__device__ void kah(float &t, float &c, float v) {
    float y = v - c, z = t + y;
    c = (z - t) - y;
    t = z;
}
// LUT_ONLY (source_solver.Kernel.strato_lut_kernel, jobs/precompile.py) compiles strato_lut_build
// above and nothing below. tests/test_strato_precision.py compiles the STRATO block up to kah() on
// its own: keep this boundary below kah.
#ifdef LUT_ONLY
#if defined(GROUND_SH_L)
#error E_GROUND_SH_PATH: the LUT_ONLY unit has no ground path
#endif
#if defined(TROPO_MIE)
#error E_TROPO_MIE_UNSUPPORTED_GROUND_PATH: the LUT_ONLY unit has no ground path
#endif
#endif // LUT_ONLY
