// Stratospheric Mie phase-function lookup table builder.
// Evaluates the degree-32 Legendre expansion at STRATO_LUT_BINS + 1 cosines in [-1, 1]
// and stores the table right after the 33*FW input coefficients.

#include "common/config.cuh"
#include "common/profiles.cuh"

#ifdef STRATO
extern "C" __global__ void strato_lut_build(float *chi) {
    const int k = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (k < (STRATO_LUT_BINS + 1) * FW) {
        const int i = k / FW, w = k % FW;
        const float u = -1.f + (float)i * (2.f / (float)STRATO_LUT_BINS);
        chi[33 * FW + k] = strato_phase_node(u, w, chi);
    }
}
#endif
